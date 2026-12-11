"""from recommendation_service import safe_run_recommendation

query = "Recommend top 5 Nike sneakers"

result = safe_run_recommendation(query)

print(result)"""

"""from recommendation_service import run_recommendation


if __name__ == "__main__":
    query = "Recommend top 5 Nike sneakers"

    result = run_recommendation(query)

    print("\nRESULTS:")
    print(result["results"])"""

"""from recommendation_service import safe_run_recommendation


if __name__ == "__main__":

    query = "Recommend top 5 Nike sneakers"

    result = safe_run_recommendation(query)

    print("\n" + "=" * 60)
    print("QUERY")
    print("=" * 60)
    print(result["query"])

    print("\n" + "=" * 60)
    print("PLAN")
    print("=" * 60)
    print(result.get("plan"))

    print("\n" + "=" * 60)
    print("SQL")
    print("=" * 60)
    print(result.get("sql"))

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(result.get("results"))

    print("\n" + "=" * 60)
    print("RANKED")
    print("=" * 60)
    print(result.get("ranked"))

    print("\n" + "=" * 60)
    print("RESPONSE")
    print("=" * 60)
    print(result.get("response"))

    print("\n" + "=" * 60)
    print("STATUS")
    print("=" * 60)
    print("SUCCESS:", result.get("success"))"""


from app.recommendation.recommendation_service import safe_run_recommendation


# ============================================================
# TEST CASES
# ============================================================

TEST_CASES = {
    1: "Recommend top 5 Nike running shoes",

    2: "Recommend top 5 Nike running shoes and top 5 Adidas running shoes",

    3: "Recommend top 10 running shoes under Rs. 3000",

    4: "Recommend top 20 Nike running shoes",

    5: "Recommend top 30 Nike sneakers",

    6: "Recommend cheap Nike running shoes",

    7: "Recommend highly rated Adidas running shoes",

    8: "Recommend Nike casual shoes and Adidas sports shoes",

    9: "Recommend top 3 Nike and Adidas running shoes respectively",
}


# ============================================================
# SELECT ONE TEST CASE
# ============================================================

selected_test = 1


# ============================================================
# RUN TEST
# ============================================================

if __name__ == "__main__":

    query = TEST_CASES[selected_test]

    result = safe_run_recommendation(query)

    # ========================================================
    # QUERY
    # ========================================================

    print("\n" + "=" * 80)
    print("QUERY")
    print("=" * 80)

    print(query)

    # ========================================================
    # PLANNER
    # ========================================================

    print("\n" + "=" * 80)
    print("PLANNER")
    print("=" * 80)

    print(result.get("plan"))

    # ========================================================
    # SQL GENERATOR
    # ========================================================

    print("\n" + "=" * 80)
    print("SQL GENERATOR")
    print("=" * 80)

    sql_queries = result.get("sql")

    if sql_queries:

        for sql_query in sql_queries:
            print(f"\nSTEP {sql_query.step_id}")
            print(sql_query.sql)

    else:
        print("No SQL generated.")

    # ========================================================
    # EXECUTOR
    # ========================================================

    print("\n" + "=" * 80)
    print("EXECUTOR")
    print("=" * 80)

    results = result.get("results")

    if results:

        for query_result in results:

            print(f"\nSTEP ID: {query_result.step_id}")
            print(f"ROW COUNT: {query_result.row_count}")
            print(f"COLUMNS: {query_result.columns}")

            print("\nFIRST 3 ROWS:")

            for row in query_result.rows[:3]:
                print(row)

    else:
        print("No executor results.")

    # ========================================================
    # RANKER
    # ========================================================

    print("\n" + "=" * 80)
    print("RANKER")
    print("=" * 80)

    print(result.get("ranked"))

    # ========================================================
    # RESPONSE GENERATOR
    # ========================================================

    print("\n" + "=" * 80)
    print("RESPONSE GENERATOR")
    print("=" * 80)

    print(result.get("response"))

    # ========================================================
    # STATUS
    # ========================================================

    print("\n" + "=" * 80)
    print("STATUS")
    print("=" * 80)

    print("SUCCESS:", result.get("success"))
