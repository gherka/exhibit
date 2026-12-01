'''
The intended use of Exhibit is via a command line. However, on occasion, you might want to
incorporate the generation of anonymised datasets into existing Python scripts. This script
demonstrates the basic API that covers both the generation of the specification and the
generation of data.

Run the script from the exhibit/recipes folder
'''

import pandas as pd
from exhibit import exhibit as xbt
from exhibit.core.spec import (
    ExhibitSpec, UUIDColumn, CategoricalColumn, NumericalColumn, DateColumn)

datasource_path = "../exhibit/sample/_data/inpatients.csv"
spec_path = "../exhibit/sample/_spec/inpatients_demo.yml"

# SPECIFICATION
# 1. FROM CSV
original_df = pd.read_csv(datasource_path)

# output="specification" is a scripting-only option that will output a dictionary as it would be
# written to a .YML file so you can make changes before saving it
exhibit_spec = xbt.Exhibit(command="fromdata", source=original_df, output="specification")
spec = exhibit_spec.generate()

print(spec["metadata"]["number_of_rows"]) # => 10225

# 2. FROM SCRATCH using bare dict
spec = ExhibitSpec()
spec_dict = spec.to_dict()

spec_dict["metadata"]["number_of_rows"] = 1000
spec_dict["metadata"]["uuid_columns"] = ["id"]
spec_dict["metadata"]["categorical_columns"] = ["hospital"]
spec_dict["metadata"]["numerical_columns"] = ["count"]
spec_dict["metadata"]["date_columns"] = ["discharge_date"]

spec_dict["columns"]["id"] = UUIDColumn(uuid_seed=0)
spec_dict["columns"]["hospital"] = CategoricalColumn("hospital", uniques=5, anon_set="regex=HOSP[1-9]{2}")
spec_dict["columns"]["count"] = NumericalColumn(distribution="normal", distribution_parameters={"target_min":1, "target_max":1000})
spec_dict["columns"]["discharge_date"] = DateColumn("discharge_date", uniques=360 * 2, from_date="2020-01-01", cross_join=False)

exhibit_data = xbt.Exhibit(command="fromspec", source=spec_dict, output="dataframe")
anon_df = exhibit_data.generate()

print(anon_df.shape) # => (1000, 4)

# 3. FROM SCRATCH using ExhibitSpec object
spec = ExhibitSpec()
spec["metadata"]["number_of_rows"] = 1000

spec.add_column(UUIDColumn(name="id", uuid_seed=0))
spec.add_column(CategoricalColumn(name="hospital", uniques=5, anon_set="regex=HOSP[1-9]{2}"))
spec.add_column(NumericalColumn(name="count", distribution="normal", distribution_parameters={"target_min":1, "target_max":1000}))
spec.add_column(DateColumn(name="discharge_date", uniques=360 * 2, from_date="2020-01-01", cross_join=False))

spec_dict = spec.to_dict()

exhibit_data = xbt.Exhibit(command="fromspec", source=spec_dict, output="dataframe")
anon_df = exhibit_data.generate()

print(anon_df.shape) # => (1000, 4)

# DATA

# output="dataframe" is a scripting-only option that will output a Pandas DataFrame as it would be
# exported to a .csv so you can make changes before saving it
exhibit_data = xbt.Exhibit(command="fromspec", source=spec_path, output="dataframe")
anon_df = exhibit_data.generate()

print(anon_df.shape) # => (1448, 9)
