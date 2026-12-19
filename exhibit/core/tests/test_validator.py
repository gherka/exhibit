'''
Unit and reference tests for the Exhibit package
'''

# Standard library imports
import sys
import unittest
from unittest.mock import Mock
from copy import deepcopy
from io import StringIO
from contextlib import redirect_stdout
from unittest.mock import patch

# Exhibit imports
from exhibit.core.constants import ORIGINAL_VALUES_PAIRED
from exhibit.core.spec import ExhibitSpec, CategoricalColumn

# Module under test (or more correctly, class and its methods)
from exhibit.core.validator import newValidator as tm

class validatorTests(unittest.TestCase):
    '''
    Validator is checking for a few instances of where user edits of the
    specification can break data generation or cause it to behave in
    unexpected ways
    '''

    def test_running_of_the_validator(self):
        '''
        Validator should run all methods with "validate" in their name
        and return False if any of them return False
        '''

        validatorMock = Mock()

        validatorMock.validate_1 = Mock()
        validatorMock.validate_1.return_value = True

        validatorMock.validate_2 = Mock()
        validatorMock.validate_2.return_value = False

        validatorMock.not_run = Mock()

        self.assertFalse(tm.run_validator(validatorMock))

        validatorMock.validate_1.assert_called()
        validatorMock.validate_2.assert_called()
        validatorMock.not_run.assert_not_called()

    def test_column_names_duplicates(self):
        '''
        There should be no duplicates!
        '''

        validatorMock = Mock()

        test_dict = {
            "columns": {
                "Board Code": {
                    "cross_join_all_unique_values": False,
                    "anonymise": True,
                    "anonymising_set": "random"
                },
                "Board":  {
                    "cross_join_all_unique_values": False,
                    "anonymise": True,
                    "anonymising_set": "random"
                },
            },
            "derived_columns": {
                "Board Code": "Board Code"
            }

        }

        self.assertFalse(tm.validate_column_names(validatorMock, spec_dict=test_dict))

    def test_metadata_has_a_valid_number_of_rows(self):
        '''
        The number of rows requested by the user can't
        be more than the multiplication of numbers of
        unique values in columns set to NOT have any
        missing values
        '''

        #check the user isn't under-shooting with the number of rows
        test_spec = {
            "metadata":{"number_of_rows":4},
            "columns": {
                "A": {
                    "type":"categorical",
                    "original_values": "dataframe",
                    "uniques":5,
                    "cross_join_all_unique_values": True
                },
                "B": {
                    "type":"categorical",
                    "original_values": "dataframe",
                    "uniques":2,
                    "cross_join_all_unique_values": True
                }
            }
        }

        #mock up a validator class just to satisfy function parameters
        validatorMock = Mock()

        test_func = tm.validate_number_of_rows(validatorMock, test_spec)

        self.assertFalse(test_func)

    def test_linked_cols_shared_attributes(self):
        '''
        If linked columns have different attributes, like the anon_set ("random" by default)
        for generation it will cause issues.
        '''

        validatorMock = Mock()

        espec = ExhibitSpec()
        espec.add_column(CategoricalColumn(name="Board", category_names=["A", "B"]))
        espec.add_column(CategoricalColumn(name="Hospital", category_names=["AA","AAA","BB"]))

        test_dict = espec.to_dict()
        test_dict["linked_columns"] = [[0, ["Board", "Hospital"]]]

        test_dict1 = deepcopy(test_dict)
        test_dict1["columns"]["Board"]["anonymising_set"] = "fish"

        self.assertFalse(tm.validate_linked_cols(validatorMock, spec_dict=test_dict1))

    @patch("exhibit.core.utils.is_paired")
    def test_anonymising_set_lengths(self, mock_is_paired):
        '''
        Anonomyising sets should have at least the same
        number of values as the source data to maintain
        weights and probability vectors
        '''

        mock_is_paired.return_value = False

        test_dict = {
            "metadata": {
                "inline_limit": 30
            },
            "columns": {
                "Board Code": {
                    "uniques": 20,
                    "type":"categorical",
                    "anonymising_set": "mountains.range"
                }
            }
        }

        testValidator = tm(test_dict)

        self.assertFalse(
            tm.validate_anonymising_set_length(testValidator, spec_dict=test_dict)
            )

    def test_anonymising_set_width(self):
        '''
        When used against a linked column, the anonymising set
        should have at least the same number of columns as the
        source material.

        Mountains set has just 2 columns: range and peak
        '''

        validatorMock = Mock()

        test_dict = {
            "columns": {
                "Board": {
                    "anonymising_set": "mountains"
                }
            },
            "linked_columns": [[0, ["Board", "Local Authority", "GP Practice"]]]
        }

        self.assertFalse(
            tm.validate_anonymising_set_width(validatorMock, spec_dict=test_dict)
            )

    def test_basic_constraints(self):
        '''
        Basic constraints are only valid if they can be tokenised into 3 elements
        '''

        validatorMock = Mock()

        test_dict_1 = {
            "metadata": {
                "categorical_columns": [],
                "numerical_columns" : [
                    "Spam Eggs",
                    "Spam",
                    "Eggs"
                ]
            },
            "constraints": {
                "basic_constraints": [
                    "Spam Eggs > Spam",
                    ]
            }
        }

        test_dict_2 = {
            "metadata": {
                "categorical_columns": [
                    "Bacon"
                ],
                "numerical_columns" : [
                    "Spam Eggs",
                    "Spam",
                    "Eggs"
                ]
            },
            "constraints": {
                "basic_constraints": [
                    "Bacon > Spam",
                    ]
            }
        }

        self.assertFalse(
            tm.validate_basic_constraints(validatorMock, spec_dict=test_dict_1)
            )

        self.assertFalse(
            tm.validate_basic_constraints(validatorMock, spec_dict=test_dict_2)
            )

    def test_distribution_parameters(self):
        '''
        Make sure user adds all parameters required for each
        distribution.
        '''

        validatorMock = Mock()

        test_dict = {
            "metadata": {
                "numerical_columns" : [
                    "Spam"
                ]
            },
            "columns": {
                "Spam" : {
                    "distribution" : "weighted_uniform",
                    "distribution_parameters": {
                        "not_a_parameter": 1000
                    }
                }
            }
        }

        self.assertFalse(
            tm.validate_distribution_parameters(
                validatorMock, spec_dict=test_dict)
            )

    def test_linked_cols_ignore_paired_columns(self):
        '''
        Paired columns follow their parent's anonymising set, so they
        have no say in whether the linked columns have matching sets.
        '''

        validatorMock = Mock()

        test_dict = {
            "columns": {
                "Board": {
                    "type"            : "categorical",
                    "anonymising_set" : "mountains.range",
                    "original_values" : "See DB table: mountains",
                },
                "Board Code": {
                    "type"            : "categorical",
                    "parent_column"   : "Board",
                    "original_values" : ORIGINAL_VALUES_PAIRED,
                },
            },
            "linked_columns": [[0, ["Board", "Board Code"]]]
        }

        self.assertTrue(tm.validate_linked_cols(validatorMock, spec_dict=test_dict))

    def test_paired_cols_structure(self):
        '''
        Parent columns and their children must point at each other. All of the ways
        in which they can be inconsistent are reported with a message that says
        what's wrong.
        '''

        validatorMock = Mock()

        valid_dict = {
            "columns": {
                "Parent": {
                    "type"            : "categorical",
                    "original_values" : "See DB table: temp_x_Parent",
                    "paired_columns"  : ["Child"],
                },
                "Child": {
                    "type"            : "categorical",
                    "parent_column"   : "Parent",
                    "original_values" : ORIGINAL_VALUES_PAIRED,
                },
                "Number": {
                    "type"            : "continuous",
                },
            }
        }

        self.assertTrue(tm.validate_paired_cols(validatorMock, spec_dict=valid_dict))

        def parent_lists_unknown_column(d):
            d["columns"]["Parent"]["paired_columns"].append("Ghost")

        def parent_lists_normal_column(d):
            d["columns"]["Child"]["original_values"] = "See DB table: temp_x_Child"

        def child_names_another_parent(d):
            d["columns"]["Other"] = {
                "type": "categorical", "original_values": "See DB table: temp_x_Other",
                "paired_columns": []}
            d["columns"]["Child"]["parent_column"] = "Other"

        def normal_column_has_parent(d):
            d["columns"]["Stray"] = {
                "type": "categorical", "original_values": "See DB table: temp_x_Stray",
                "parent_column": "Parent"}

        def child_has_no_parent(d):
            d["columns"]["Child"]["parent_column"] = "Ghost"

        def parent_is_not_categorical(d):
            d["columns"]["Parent"]["paired_columns"] = []
            d["columns"]["Child"]["parent_column"] = "Number"

        def parent_is_a_child(d):
            d["columns"]["Child2"] = {
                "type": "categorical", "original_values": ORIGINAL_VALUES_PAIRED,
                "parent_column": "Child"}

        def parent_does_not_list_child(d):
            d["columns"]["Parent"]["paired_columns"] = []

        cases = [
            ("unknown paired column", parent_lists_unknown_column,
                "there is no such column"),
            ("paired column is not a child", parent_lists_normal_column,
                "is not a child column"),
            ("child names another parent", child_names_another_parent,
                "names 'Other' as its parent_column"),
            ("parent_column on a normal column", normal_column_has_parent,
                "has a parent_column but its original_values"),
            ("child without a parent", child_has_no_parent,
                "has no valid parent_column"),
            ("parent not categorical", parent_is_not_categorical,
                "must be a categorical column"),
            ("parent is a child", parent_is_a_child,
                "is itself a child column"),
            ("parent doesn't list child", parent_does_not_list_child,
                "doesn't list 'Child' in paired_columns"),
        ]

        for name, edit, message in cases:
            with self.subTest(name):
                test_dict = deepcopy(valid_dict)
                edit(test_dict)

                output = StringIO()
                with redirect_stdout(output):
                    result = tm.validate_paired_cols(validatorMock, spec_dict=test_dict)

                self.assertFalse(result)
                self.assertIn("Parent / child (paired) columns are inconsistent", output.getvalue())
                self.assertIn(message, output.getvalue())

    def test_anonymising_set_lengths_ignore_custom_functions(self):
        '''
        Custom functions generate their own values so there's nothing to compare
        the number of unique values of the column that uses them to, but this
        doesn't stop the rest of the columns from being validated.
        '''

        test_dict = {
            "metadata": {
                "inline_limit": 30
            },
            "columns": {
                "Menu": {
                    "uniques": 20,
                    "type": "categorical",
                    "anonymising_set": lambda x: "Spam",
                    "original_values": "See DB table: temp_x_Menu",
                }
            }
        }

        testValidator = tm(test_dict)

        self.assertTrue(
            tm.validate_anonymising_set_length(testValidator, spec_dict=test_dict))

        # columns after the one with a custom function are still validated
        test_dict["columns"]["Board Code"] = {
            "uniques": 20,
            "type": "categorical",
            "anonymising_set": "mountains.range",
            "original_values": "See DB table: temp_x_Board Code",
        }

        testValidator = tm(test_dict)

        self.assertFalse(
            tm.validate_anonymising_set_length(testValidator, spec_dict=test_dict))

    def test_no_repeating_colums_in_linked_groups(self):
        '''
        Each column could only be in one linked group - otherwise,
        it's impossible to determine how it should be generated.
        '''

        validatorMock = Mock()

        test_dict = {
            "linked_columns": [
                [0, ["A", "B", "C"]],
                [1, ["A", "D"]]
            ]
        }

        self.assertFalse(
            tm.validate_no_repeating_columns_in_linked_groups(
                validatorMock, spec_dict=test_dict)
            )

    def test_metadata_columns_match_spec(self):
        '''
        The list of numerical / date / categorical columns in the metadata
        should match the columns in the spec. If any are missing, add them and
        output a warning message. This can happen when the spec is manually edited.
        '''

        validatorMock = Mock()

        test_dict = {
            "metadata" : {
                "uuid_columns"       : [],
                "categorical_columns": [],
                "numerical_columns"  : [],
                "date_columns"       : [],
                "geospatial_columns" : [],
            },
            "columns" : {
                "uuid_A" : {
                    "type" : "uuid"
                },
                "cat_A" : {
                    "type" : "categorical"
                }
            }

        }

        capturedOutput = StringIO()
        sys.stdout = capturedOutput

        tm.validate_metadata_columns(validatorMock, spec_dict=test_dict)

        # reset standard out
        sys.stdout = sys.__stdout__

        self.assertEqual(
            "VALIDATION WARNING: Metadata updated with missing columns",
            capturedOutput.getvalue().strip()
        )

if __name__ == "__main__" and __package__ is None:
    #overwrite __package__ builtin as per PEP 366
    __package__ = "exhibit"
    unittest.main(warnings="ignore")
