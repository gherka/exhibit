'''
Test the generation of weights for continuous columns
'''

# Standard library imports
import unittest

# External library imports
import pandas as pd

# Exhibit imports
from exhibit.core.sql import create_temp_table
from exhibit.db import db_util
from exhibit.core.constants import (
    ORIGINAL_VALUES_DB, MISSING_DATA_STR)

# Module under test
from exhibit.core.generate import weights as tm

class weightsTests(unittest.TestCase):
    '''
    Doc string
    '''

    @classmethod
    def setUpClass(cls):
        '''
        Create a list of tables to drop after reference tests finish
        '''

        cls._temp_tables = []

    @classmethod
    def tearDownClass(cls):
        '''
        Clean up local exhibit.db from temp tables
        '''

        db_util.drop_tables(cls._temp_tables)

    def test_equal_weight_for_single_column_exceeding_inline_limit(self):
        '''
        Missind data is a special value that might or might not appear
        in the actually generated data, hence when calculating equal
        weights, we ignore it and only divide 1 by the total number
        of valid unique values in the column.
        '''

        data = [
            ("A",),
            ("B",),
            ("C",),
            ("D",),
            ("E",),
            (MISSING_DATA_STR,)
        ]

        create_temp_table(
            table_name="temp_test_id_weights_CatC",
            col_names=["CatC"], data=data)

        self._temp_tables.append("temp_test_id_weights_CatC")

        test_dict = {
            "metadata": {
                "numerical_columns": ["NumC"],
                "inline_limit": 1,
                "id": "test_id_weights"
            },
            "columns": {
                "CatC": {
                    "type": "categorical",
                    "original_values": ORIGINAL_VALUES_DB,
                    "uniques": 5,
                    "anonymising_set": "random"
                },
                "NumC": {
                    "type": "continuous",
                }
            },
            "derived_columns" : {},
        }

        test_cols = ["CatC"]
        test_wt = tm.generate_weights_table(test_dict, test_cols)

        result_md = test_wt[("NumC", "CatC", MISSING_DATA_STR)]["weights"].weight
        result_col = test_wt[("NumC", "CatC", "A")]["weights"].weight

        self.assertEqual(result_md, 0.2)
        self.assertEqual(result_col, 0.2)

    def test_weights_for_single_column_with_original_values(self):
        '''
        Doc string
        '''

        values = pd.DataFrame(data={
            "CatC": list("ABCDE") + [MISSING_DATA_STR],
            "NumC": [0.05, 0.2, 0.35, 0.2, 0.2, 0.0]
        })

        test_dict = {
            "metadata": {
                "numerical_columns": ["NumC"],
                "inline_limit": 10,
                "id": "test_id_weights"
            },
            "columns": {
                "CatC": {
                    "type": "categorical",
                    "original_values": values,
                    "uniques": 5,
                    "anonymising_set": "random"
                },
                "NumC": {
                    "type": "continuous",
                }
            },
            "derived_columns" : {},
        }

        test_cols = ["CatC"]
        test_wt = tm.generate_weights_table(test_dict, test_cols)

        result_md = test_wt[("NumC", "CatC", MISSING_DATA_STR)]["weights"].weight
        result_col = test_wt[("NumC", "CatC", "A")]["weights"].weight

        self.assertEqual(result_md, 0.0)
        self.assertEqual(result_col, 0.05)

    def test_weights_for_linked_columns_with_mixed_inline_limits(self):
        '''
        Doc string
        '''

        data = [
            ("A", "A1"),
            ("A", "A2"),
            ("B", "B1"),
            ("B", "B2"),
            ("B", "B3"),
            (MISSING_DATA_STR, MISSING_DATA_STR)
        ]

        create_temp_table(
            table_name="temp_test_id_weights_1",
            col_names=["LinkCat1", "LinkCat2"], data=data)

        self._temp_tables.append("temp_test_id_weights_1")

        values = pd.DataFrame(data={
            "LinkCat1" : ["A", "B", MISSING_DATA_STR],
            "NumC": [0.1, 0.9, 0.0]
        })

        test_dict = {
            "metadata": {
                "numerical_columns": ["NumC"],
                "inline_limit": 3,
                "id": "test_id_weights"
            },
            "columns": {
                "LinkCat1": {
                    "type": "categorical",
                    "original_values": values,
                    "uniques": 2,
                    "anonymising_set": "random"
                },
                "LinkCat2": {
                    "type": "categorical",
                    "original_values": ORIGINAL_VALUES_DB,
                    "uniques": 5,
                    "anonymising_set": "random"
                },
                "NumC": {
                    "type": "continuous",
                }
            },
            "linked_columns": [(1, ["LinkCat1", "LinkCat2"])],
            "derived_columns" : {},
        }

        test_cols = ["LinkCat1", "LinkCat2"]
        test_wt = tm.generate_weights_table(test_dict, test_cols)

        self.assertEqual(
            test_wt[("NumC", "LinkCat1", MISSING_DATA_STR)]["weights"].weight, 0.0)
        self.assertEqual(
            test_wt[("NumC", "LinkCat1", "B")]["weights"].weight, 0.9)
        self.assertEqual(
            test_wt[("NumC", "LinkCat2", MISSING_DATA_STR)]["weights"].weight, 0.2)
        self.assertEqual(
            test_wt[("NumC", "LinkCat2", "B1")]["weights"].weight, 0.2)

    def test_weights_of_columns_drawn_from_a_db_set_are_uniform(self):
        '''
        The set can be a single column, a whole linked set or a whole paired set
        '''

        mountains = ["range", "peak"]
        cases = [
            # column name, anonymising_set, linked_columns, paired_columns
            ("peak", "mountains.peak", [], []),
            ("peak", "mountains", [(1, mountains)], []),
            ("peak", "mountains", [], ["other"]),
        ]

        for col, anon_set, linked, paired in cases:
            with self.subTest(anon_set=anon_set, linked=linked, paired=paired):

                spec_dict = {
                    "metadata" : {"id" : "unused"},
                    "linked_columns" : linked,
                    "columns" : {col : {
                        "anonymising_set" : anon_set,
                        "uniques" : 4,
                        "paired_columns" : paired,
                    }},
                }

                result = tm._generate_weights_dataframe_from_sql(
                    col, spec_dict, ["num"])

                self.assertEqual(set(result["num"]), {0.25})
                self.assertFalse(result[col].duplicated().any())

    def test_weights_of_linked_random_column_come_from_its_group_table(self):
        '''
        The values are in the hierarchy's table; the user linked group (0) that
        comes before it is passed over
        '''

        create_temp_table(
            table_name="temp_weights_cov_1", col_names=["board", "site"],
            data=[("X", "X0"), ("X", "X1"), ("Y", "Y0")])
        self._temp_tables.append("temp_weights_cov_1")

        spec_dict = {
            "metadata" : {"id" : "weights_cov"},
            "linked_columns" : [(0, ["sex", "age"]), (1, ["board", "site"])],
            "columns" : {"site" : {"anonymising_set" : "random", "uniques" : 3}},
        }

        result = tm._generate_weights_dataframe_from_sql("site", spec_dict, ["num"])

        self.assertListEqual(result["site"].to_list(), ["X0", "X1", "Y0"])

if __name__ == "__main__" and __package__ is None:
    #overwrite __package__ builtin as per PEP 366
    __package__ = "exhibit"
    unittest.main(warnings="ignore")
