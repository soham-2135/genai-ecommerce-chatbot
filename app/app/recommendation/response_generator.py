"""
response_generator.py
---------------------
Converts a ranked list of products into a structured natural-language
recommendation response.

Responsibilities:
  - Format ranked products into a readable prompt context
  - Call the LLM with the response generator prompt
  - Parse and validate the JSON response
  - Return a structured dict with message + recommendations

Does NOT:
  - Execute SQL queries
  - Rank or score products
  - Make planning decisions
  - Invent products, prices, or URLs

Mirrors analytics/insight_generator.py in architecture.
Only the prompt, output structure, and parsing logic differ.
"""

import json
import logging
import os
from typing import Any

from groq import Groq
from dotenv import load_dotenv

from app.recommendation.planner import ExecutionPlan
from app.recommendation.prompts import RESPONSE_GENERATOR_SYSTEM_PROMPT, RESPONSE_GENERATOR_USER_TEMPLATE

load_dotenv()
logger = logging.getLogger(__name__)

_client             = Groq()
_model              = os.environ["GROQ_MODEL"]
_REQUIRED_PRODUCT_FIELDS = {
    "rank", "product_id", "product_name", "brand",
    "category", "price", "rating", "review_count",
    "product_url", "reason",
}


# ── Errors ────────────────────────────────────────────────────────────────────

class ResponseGeneratorError(Exception):
    """Raised when response generation fails or produces an invalid structure."""


# ── Core ──────────────────────────────────────────────────────────────────────

def generate(query: str, ranked_products: list[list[dict[str, Any]]], execution_plan: ExecutionPlan) -> dict[str, Any]:
    """
    Convert a ranked product list into a structured recommendation response.

    The response contains a natural-language message explaining the recommendations
    and a list of product dicts in ranked order.

    The LLM is instructed never to reorder the ranked list or fabricate product data.

    Args:
        query:           The original natural-language recommendation request.
        ranked_products: Ranked list of product dicts from ranker.rank().
                         Must contain at least one product.

    Returns:
        A dict with the following structure:
            {
                "message": "Natural-language explanation of the recommendations",
                "recommendations": [
                    {
                        "rank":         int,
                        "product_id":   int,
                        "product_name": str,
                        "brand":        str,
                        "category":     str,
                        "price":        int,
                        "rating":       float,
                        "review_count": int,
                        "product_url":  str,
                        "reason":       str,
                    },
                    ...
                ]
            }

    Raises:
        ResponseGeneratorError: if the LLM call fails or returns an invalid structure.
    """
    if not ranked_products:
        logger.warning("response_generator received an empty ranked_products list")
        raise ResponseGeneratorError("Cannot generate a response for an empty product list")

    logger.info(
        "Generating recommendation response for query: %s (%d products)",
        query,
        len(ranked_products),
    )

    group_names = _build_group_names(execution_plan)

    products_context = _format_ranked_products(ranked_products,group_names,)

    user_message     = RESPONSE_GENERATOR_USER_TEMPLATE.format(
        query=query,
        ranked_products=products_context,
    )

    try:
        response = _client.chat.completions.create(
            model=_model,
            temperature=0.3,   # slight creativity for natural, varied prose
            max_tokens=4096,
            messages=[
                {"role": "system", "content": RESPONSE_GENERATOR_SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
        )
    except Exception as e:
        logger.error("LLM call failed in response_generator: %s", e)
        raise ResponseGeneratorError(f"LLM call failed: {e}") from e

    raw = response.choices[0].message.content.strip()
    logger.debug("Raw response_generator output: %s", raw[:200])

    return _parse_response(raw)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _format_ranked_products(    ranked_products: list[list[dict[str, Any]]], group_names: list[str]) -> str:
    """
    Serialise the ranked product list into a compact JSON string
    suitable for inclusion in the LLM prompt.

    Only the fields the LLM needs are included to stay within token budget.

    Args:
        ranked_products: List of ranked product dicts from ranker.rank().

    Returns:
        A formatted JSON string.
    """

    groups = []

    for idx, product_group in enumerate(ranked_products):

        slim_product: list[dict[str, Any]] = []

        group_name = (
            group_names[idx]
            if idx < len(group_names)
            else f"Group {idx+1}"
        )

        for product in product_group:

            slim_product.append({
                "rank":         product.get("rank"),
                "product_id":   product.get("product_id"),
                "product_name": product.get("product_name"),
                "brand":        product.get("brand"),
                "category":     product.get("category"),
                "subcategory":  product.get("subcategory"),
                "price":        product.get("price"),
                "rating":       product.get("rating"),
                "review_count": product.get("review_count"),
                "product_url":  product.get("product_url"),
                "score":        product.get("score"),
            })

        groups.append(
            {
                "group_name":group_name,
                "products":slim_product
             },

        )


    return json.dumps(
        {"recommendation_groups": groups },
        indent=2
    )

def _build_group_names(execution_plan : ExecutionPlan) -> list[str]:
    """
    Build human-readable group names
    from planner step descriptions.
    """

    group_names = []

    for step in execution_plan.steps:
        group_names.append(step.description)

    return group_names




def _parse_response(raw: str) -> dict[str, Any]:
    """
    Parse and validate the LLM's JSON response.

    Expected structure:

    {
        "message": "...",
        "recommendation_groups": [
            {
                "group_name": "...",
                "products": [
                    {
                        "rank": 1,
                        "product_id": 123,
                        "product_name": "...",
                        "brand": "...",
                        "category": "...",
                        "price": 1999,
                        "rating": 4.5,
                        "review_count": 1000,
                        "product_url": "...",
                        "reason": "..."
                    }
                ]
            }
        ]
    }

    The parser validates structure only. It does not rank, reorder,
    modify, or invent any recommendation data.
    """

    cleaned = (
        raw.strip()
        .removeprefix("```json")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )

    try:
        data = json.loads(cleaned)

    except json.JSONDecodeError as e:
        logger.error(
            "Failed to parse response_generator JSON: %s\nRaw: %s",
            e,
            raw,
        )

        raise ResponseGeneratorError(
            f"Response generator returned invalid JSON: {e}"
        ) from e

    # ── Top-level validation ─────────────────────────────────────────────

    if "message" not in data:
        raise ResponseGeneratorError(
            "Response generator missing required key: 'message'"
        )

    if (
        "recommendation_groups" not in data
        or not isinstance(data["recommendation_groups"], list)
    ):
        raise ResponseGeneratorError(
            "Response generator missing or invalid "
            "'recommendation_groups' list"
        )

    if len(data["recommendation_groups"]) == 0:
        raise ResponseGeneratorError(
            "Response generator returned no recommendation groups"
        )

    # ── Group validation ─────────────────────────────────────────────────

    for group_index, group in enumerate(
        data["recommendation_groups"]
    ):

        if not isinstance(group, dict):
            raise ResponseGeneratorError(
                f"Recommendation group at index "
                f"{group_index} must be an object"
            )

        if "group_name" not in group:
            raise ResponseGeneratorError(
                f"Recommendation group at index "
                f"{group_index} missing required key: 'group_name'"
            )

        if (
            "products" not in group
            or not isinstance(group["products"], list)
        ):
            raise ResponseGeneratorError(
                f"Recommendation group at index "
                f"{group_index} missing or invalid 'products' list"
            )

        if len(group["products"]) == 0:
            raise ResponseGeneratorError(
                f"Recommendation group at index "
                f"{group_index} contains no products"
            )

        # ── Product validation ──────────────────────────────────────────

        for product_index, product in enumerate(
            group["products"]
        ):

            if not isinstance(product, dict):
                raise ResponseGeneratorError(
                    f"Product at group {group_index}, "
                    f"index {product_index} must be an object"
                )

            missing = _REQUIRED_PRODUCT_FIELDS - product.keys()

            if missing:
                raise ResponseGeneratorError(
                    f"Product at group {group_index}, "
                    f"index {product_index} missing required "
                    f"fields: {sorted(missing)}"
                )

    logger.info(
        "Response parsed successfully: %d recommendation group(s)",
        len(data["recommendation_groups"]),
    )

    return {
        "message": str(data["message"]),
        "recommendation_groups": data["recommendation_groups"],
    }
