'''
Reference tests for the Exhibit package
'''

# Standard library imports
import unittest
from pathlib import Path
import tempfile
from os.path import join
from collections import namedtuple

# External imports
import pandas as pd

# Exhibit imports
from exhibit.core.utils import package_dir

# Module under test
from exhibit.core import exhibit  as tm

def replace_nested_dict_values(d1, d2):
    '''
    Recursive replacement of dictionary values in matching keys
    or adding new ones.
    '''

    for key2 in d2:
        if key2 in d1:
            if isinstance(d1[key2], dict):
                replace_nested_dict_values(d1[key2], d2[key2])
            else:
                d1[key2] = d2[key2]
        else:
            d1[key2] = d2[key2]

def temp_exhibit(
    filename="inpatients.csv",
    fromdata_namespace=None,
    fromspec_namespace=None,
    test_spec_dict=None,
    return_spec=True,
    return_df=True,
    ):
    '''
    A helper method to generate and read custom specifications

    Parameters
    ----------
    filename : str or pd.DataFrame
        the .csv to use as the base for spec / df generation
    fromdata_namespace : dict
        dictionary with testing values for creating a spec
    fromspec_namespace : dict
        dictionary with testing values for running generation command
    test_spec_dict : dict
        dictionary with testing values for user spec: used to update the spec
        generated from filename csv or DataFrame
    return_spec : boolean
        sometimes you only want to generate the csv and don't need the spec,
        like in performance benchmark testing
    return_df : boolean
        sometimes you only want to generate a spec; if return_df is False
        then the second element in the return tuple is None

    Returns
    -------
    A named tuples with spec dict and the generated dataframe
    '''

    returnTuple = namedtuple("TestRun", ["temp_spec", "temp_df"])
    temp_spec = None
    temp_df = None

    if isinstance(filename, dict) or \
    (isinstance(filename, str) and filename[-3:] == "yml"):
        source = "yml"
    else:
        source = "csv"

    # function has five paths:
    # 1) given .csv filename (or DataFrame) produce just a spec
    # 2) given .csv filename (or DataFrame) produce a spec and a demo .csv
    # 3) given a .yml filename (or dict) produce a demo .csv
    # 4) given a .yml filename (or dict) produce a spec
    # 5) given a .yml filename (or dict) produce a spec and a demo .csv

    # it's important to only generate appropriate parts because they are measured
    # separetely in performance benchmarking tests.

    # if source is data, we always produce a spec (can't have demo data without it)
    if source == "csv":

        with tempfile.TemporaryDirectory() as td:

            temp_spec_name = "_.yml"
            f_name = join(td, temp_spec_name)

            # for internal use when testing with a custom dataframe, not a static file
            if isinstance(filename, pd.DataFrame):
                default_data_path = filename
            else:
                default_data_path = Path(package_dir("sample", "_data", filename))

            fromdata_defaults = {
                "command"           : "fromdata",
                "source"            : default_data_path,
                "inline_limit"      : 30,
                "verbose"           : True,
                "output"            : f_name,
                "skip_columns"      : [],
                "equal_weights"     : False,
                "linked_columns"    : None
            }

            #Update namespaces
            if fromdata_namespace:
                fromdata_defaults.update(fromdata_namespace)

            xA = tm.Exhibit(**fromdata_defaults)
            xA.read_data()
            xA.generate_spec()

            if return_df:

                xA.write_spec()
                fromspec_defaults = {
                    "command"           : "fromspec",
                    "source"            : Path(f_name),
                    "verbose"           : True,
                }

                if fromspec_namespace:
                    fromspec_defaults.update(fromspec_namespace)

                xA = tm.Exhibit(**fromspec_defaults)
                xA.read_spec()

                if test_spec_dict:
                    replace_nested_dict_values(xA.spec_dict, test_spec_dict)

                if xA.validate_spec():
                    xA.execute_spec()

                temp_df = xA.anon_df

            if return_spec:
                temp_spec=xA.spec_dict

    if source == "yml":

        # for internal use when testing with a custom spec_dict, not a static file
        if isinstance(filename, dict):
            default_spec_path = filename
        else:
            default_spec_path = Path(package_dir("sample", "_spec", filename))

        fromspec_defaults = {
            "command"           : "fromspec",
            "source"            : default_spec_path,
            "verbose"           : True,
        }

        if fromspec_namespace:
            fromspec_defaults.update(fromspec_namespace)

        xA = tm.Exhibit(**fromspec_defaults)
        xA.read_spec()

        if test_spec_dict:
            replace_nested_dict_values(xA.spec_dict, test_spec_dict)

        if return_spec:
            temp_spec = xA.spec_dict

        if return_df:

            if xA.validate_spec():
                xA.execute_spec()

            temp_df = xA.anon_df

    return returnTuple(temp_spec, temp_df)

if __name__ == "__main__" and __package__ is None:
    #overwrite __package__ builtin as per PEP 366
    __package__ = "exhibit"
    unittest.main(warnings="ignore")
