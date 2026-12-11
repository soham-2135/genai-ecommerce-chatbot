from app.analytics.analytics_service import safe_run_analytics


# ============================================================
# TEST CASES
# ============================================================

TEST_CASES = {
    1: "What was the total revenue in May 2026?",

    2: "Which brand generated the highest revenue in May 2026?",

    3: "What were the top 5 best selling products?",

    4: "Which category generated the most revenue?",

    5: "Show monthly revenue trend for 2026",

    6: "What was Nike revenue in May 2024?",

    7: "Which products sold the most units in May 2026?",

    8: "Compare Adidas and Nike revenue in May 2026",

    9: "Which brand had the highest average rating?",
}


# ============================================================
# SELECT TEST
# ============================================================

selected_test = 6


# ============================================================
# RUN TEST
# ============================================================

if __name__ == "__main__":

    query = TEST_CASES[selected_test]

    result = safe_run_analytics(query)

    # ========================================================
    # QUERY
    # ========================================================

    print("\n" + "=" * 80)
    print("QUERY")
    print("=" * 80)

    print(query)

    # ========================================================
    # STATUS
    # ========================================================

    print("\n" + "=" * 80)
    print("STATUS")
    print("=" * 80)

    print("SUCCESS:", result.get("success"))

    if not result.get("success"):

        print("STAGE :", result.get("stage"))
        print("ERROR :", result.get("error"))
        print("DETAIL:", result.get("detail"))

        exit()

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

    for sql_query in sql_queries:

        print(f"\nSTEP {sql_query.step_id}")
        print(sql_query.sql)

    # ========================================================
    # EXECUTOR
    # ========================================================

    print("\n" + "=" * 80)
    print("EXECUTOR")
    print("=" * 80)

    results = result.get("results")

    for query_result in results:

        print(f"\nSTEP ID   : {query_result.step_id}")
        print(f"ROW COUNT : {query_result.row_count}")
        print(f"COLUMNS   : {query_result.columns}")

        print("\nFIRST 5 ROWS:")

        for row in query_result.rows[:5]:
            print(row)

    # ========================================================
    # INSIGHT GENERATOR
    # ========================================================

    print("\n" + "=" * 80)
    print("INSIGHT GENERATOR")
    print("=" * 80)

    print(result.get("insights"))
