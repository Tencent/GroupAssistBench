import unittest

from tools.build_eval_bundle import dedup_query_lines


class QueryDedupTest(unittest.TestCase):
    def test_keep_corrected_time_in_query(self):
        query = "请帮忙确认项目讨论会改到下午 14:00\n请帮忙确认项目讨论会改到下午 15:00"
        self.assertEqual(dedup_query_lines(query), query)

    def test_keep_nonadjacent_repetition(self):
        query = "请核对周五的交付安排\n刚才说的是其他项目\n请核对周五的交付安排"
        self.assertEqual(dedup_query_lines(query), query)

    def test_still_drop_adjacent_repetition_and_apology(self):
        line = "请核对周五的交付安排"
        self.assertEqual(dedup_query_lines(f"{line}\n@bot 抱歉，打错字了\n{line}。"), line)
