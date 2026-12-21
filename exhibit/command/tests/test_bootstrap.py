'''
Unit and reference tests for the Exhibit package
'''

# Standard library imports
import unittest
import tempfile
import sys
import os
from unittest.mock import patch
import argparse

# Module under test
from exhibit.command import bootstrap  as tm

class bootstrapTests(unittest.TestCase):
    '''
    Test command line arguments and running logic of Exhibit
    '''

    @patch("argparse.ArgumentParser.parse_args")
    @patch("exhibit.command.bootstrap.Exhibit.write_spec")
    @patch("exhibit.command.bootstrap.Exhibit.generate_spec")
    @patch("exhibit.command.bootstrap.Exhibit.read_data")
    def test_sequence_was_called_when_command_is_set_to_fromdata(
        self, mock_read, mock_generate, mock_write, mock_args):
        '''
        Mocked functions are set on the instance of mockExhibit,
        not on the class itself.

        Don't forget that you need to patch the class where
        it's being imported, not where it's created!
        '''

        mock_args.return_value = argparse.Namespace(
            command="fromdata",
            source="mock.csv"
        )
       
        tm.main()
        
        mock_read.assert_called()
        mock_write.assert_called()
        mock_generate.assert_called()

    @patch("argparse.ArgumentParser.parse_args")
    @patch("exhibit.command.bootstrap.Exhibit.write_data")
    @patch("exhibit.command.bootstrap.Exhibit.execute_spec")
    @patch("exhibit.command.bootstrap.Exhibit.validate_spec")
    @patch("exhibit.command.bootstrap.Exhibit.read_spec")
    def test_sequence_was_called_when_command_is_set_to_fromspec(
        self, mock_read, mock_validate, mock_execute, mock_write, mock_args):
        '''
        Mocked functions are set on the instance of mockExhibit,
        not on the class itself.

        Don't forget that you need to patch the class where
        it's being imported, not where it's created!
        '''
        
        mock_args.return_value = argparse.Namespace(
            command="fromspec",
            source="mock.yml"
        )

        tm.main()
        
        mock_read.assert_called()
        mock_validate.assert_called()
        mock_execute.assert_called()
        mock_write.assert_called()

    def test_string_paths_from_the_command_line(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)

        with open("mock.csv", "w", encoding="utf-8") as f:
            f.write("name,value\n" + "a,1\nb,2\nc,3\n" * 5)

        runs = [
            (["fromdata", "mock.csv"], "mock_SPEC.yml"),
            (["fromdata", os.path.abspath("mock.csv"), "-o", "mock.yml"], "mock.yml"),
            (["fromspec", "mock.yml"], "mock_DEMO.csv"),
            (["fromspec", os.path.abspath("mock.yml"), "-o", "out.csv"], "out.csv"),
        ]

        for args, expected in runs:
            with self.subTest(args=args):
                with patch.object(sys, "argv", ["exhibit", *args]):
                    tm.main()

                self.assertTrue(os.path.exists(expected))
