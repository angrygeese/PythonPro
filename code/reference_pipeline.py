"""
Pipeline for molecule processing.

Identifies molecules using SMILES notation, computes specified proterties 
into fields of the table, performs clasterization and plots the result.
"""

import csv
import operator
import os

from collections.abc import Callable
from dataclasses import dataclass
import numpy as np
from typing import Union

from faerun import Faerun
from rdkit.Chem import (
    Descriptors,
    MolFromSmiles,
    rdFingerprintGenerator,
)
from rdkit.Chem.rdchem import Mol
from rdkit.DataStructs.cDataStructs import BulkTanimotoSimilarity
from rdkit.ML.Cluster import Butina
from tmap import TMAP

@dataclass
class RequiredField:
    name: str

class RequiredFields:
    def __init__(self) -> None:
        self.mol_id = RequiredField("mol_id")
        self.smiles = RequiredField("smiles")

@dataclass
class CalculatedField(RequiredField):
    descriptor: Callable[[Mol], Union[int, float]]

    def calculate_value(self, molecule: Mol) -> Union[int, float]:
        return self.descriptor(molecule)

@dataclass
class Threshold:
    field: CalculatedField
    value: Union[int, float]
    sign: Callable[[Union[int, float], Union[int, float]], bool]

    def validate(self, molecule: Mol) -> bool:
        return self.sign(self.field.calculate_value(molecule), self.value)

class Thresholds:
    def __init__(self, *thresholds: Threshold) -> None:
        self.thresholds = thresholds

    def validate(self, molecule: Mol) -> bool:
        return all(threshold.validate(molecule) for threshold in self.thresholds)

class CalculatedFields:

    GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)

    def __init__(self) -> None:
        self.fingerprint = CalculatedField(
            name="fingerprint",
            descriptor=CalculatedFields.GENERATOR.GetFingerprint,
        )
        self.mol_weight = CalculatedField(
            name="MW",
            descriptor=Descriptors.MolWt,
        )
        self.log_p = CalculatedField(
            name="CALCULATED_FIELDS.log_p",
            descriptor=Descriptors.MolLogP,
        )
        self.tpsa = CalculatedField(
            name="TPSA",
            descriptor=Descriptors.TPSA,
        )
        self.hbd = CalculatedField(
            name="HBD",
            descriptor=Descriptors.NumHDonors,
        )
        self.hba = CalculatedField(
            name="HBA",
            descriptor=Descriptors.NumHAcceptors,
        )
        self.rot_bonds = CalculatedField(
            name="RotBonds",
            descriptor=Descriptors.NumRotatableBonds,
        )
        self.rings = CalculatedField(
            name="Rings",
            descriptor=Descriptors.RingCount,
        )
        self.qed = CalculatedField(
            name="QED",
            descriptor=Descriptors.qed,
        )
        self.ro5_pass = CalculatedField(
            name="Ro5_pass",
            descriptor=Thresholds(
                Threshold(self.mol_weight, 500, operator.le),
                Threshold(self.log_p, 5, operator.le),
                Threshold(self.hba, 5, operator.le),
                Threshold(self.hbd, 10, operator.le),
            ).validate,
        )
        self.cluster = CalculatedField(
            name="cluster",
            descriptor=self.initialize_attribute,
        )
        self.x = CalculatedField(
            name="cluster",
            descriptor=self.initialize_attribute,
        )
        self.y = CalculatedField(
            name="cluster",
            descriptor=self.initialize_attribute,
        )

    def initialize_attribute(self, value):
        return -1 if isinstance(value, Mol) else value

REQUIRED_FIELDS = RequiredFields()
CALCULATED_FIELDS = CalculatedFields()

@dataclass
class DataStream:
    filename: str
    directory: str = "."
    path: str = ""
    fields: tuple[RequiredField | CalculatedField, ...] = (
        REQUIRED_FIELDS.mol_id,
        REQUIRED_FIELDS.smiles
    )

    def __post_init__(self):
        if self.filename:
            if self.path:
                raise ValueError
            self.path = os.path.join(self.directory, self.filename)
        elif self.path:
            self.directory, self.file = os.path.split(self.path)   
    

INPUT = DataStream(
    directory=os.path.join("..", "data_folder", "tables"),
    filename="molecules.csv",
)

OUTPUT_DIR = os.path.join("..", "data_folder", "processed_data")

OUTPUT_INVALID = DataStream(
    directory=OUTPUT_DIR,
    filename="molecules_processed_invalid.csv",
)

OUTPUT_VALID = DataStream(
    directory=OUTPUT_DIR,
    filename="molecules_processed_valid.csv",
    fields=(
        REQUIRED_FIELDS.mol_id,
        REQUIRED_FIELDS.smiles,
        CALCULATED_FIELDS.mol_weight,
        CALCULATED_FIELDS.log_p,
        CALCULATED_FIELDS.tpsa,
        CALCULATED_FIELDS.hbd,
        CALCULATED_FIELDS.hba,
        CALCULATED_FIELDS.rot_bonds,
        CALCULATED_FIELDS.rings,
        CALCULATED_FIELDS.qed,
        CALCULATED_FIELDS.ro5_pass,
    ),
)

OUTPUT_STATS_LEN = 10
OUTPUT_STATS_FIELDS = (
    REQUIRED_FIELDS.mol_id,
    CALCULATED_FIELDS.mol_weight,
    CALCULATED_FIELDS.log_p,
    CALCULATED_FIELDS.tpsa,
    CALCULATED_FIELDS.qed,
    CALCULATED_FIELDS.ro5_pass,
)

OUTPUT_PLOT_NAME = "molecules"
OUTPUT_PLOT_FIELDS = (
    CALCULATED_FIELDS.cluster,
    CALCULATED_FIELDS.log_p,
    CALCULATED_FIELDS.mol_weight,
)

def update_table(input_file_path: str) -> tuple[list[dict], list[dict]]:
    """
    Computes the specified properties for each molecule from source table
    and stores results into dictionary.
    """
    with open(input_file_path, newline="", encoding="utf-8") as input_file:
        molecules_valid = []
        molecules_invalid = []
        for line in csv.DictReader(input_file):
            molecule = MolFromSmiles(line[REQUIRED_FIELDS.smiles.name])
            if molecule:
                for field in vars(CALCULATED_FIELDS).values():
                    line.update(
                        {field.name: field.calculate_value(molecule)}
                    )
                molecules_valid.append(line)
            else:
                molecules_invalid.append(line)
    return molecules_valid, molecules_invalid

def print_statistics(molecules_valid: list, molecules_invalid: list) -> None:
    """
    Prints some statistical info.
    """
    total_count = len(molecules_valid) + len(molecules_invalid)
    print(f"Valid molecules: {len(molecules_valid)} / {total_count}")
    print(f"Ro5 passed: {sum(molecule[CalculatedFields().ro5_pass.name] for molecule in molecules_valid)} / {total_count}")
    molecular_weights = [molecule[CalculatedFields().mol_weight.name] for molecule in molecules_valid]
    print(f"Molecular weights range: {min(molecular_weights):.1f} — {max(molecular_weights):.1f}")
    print()
    print(*[field.name for field in OUTPUT_STATS_FIELDS], sep="\t")
    for molecule in molecules_valid[:OUTPUT_STATS_LEN]:
        print(*[molecule[field.name] for field in OUTPUT_STATS_FIELDS], sep="\t")
    print()

def clusterize(molecules_valid: list[dict]) -> None:
    """
    Performs clasterization.
    """
    fingerprints = [
        molecule[CALCULATED_FIELDS.fingerprint.name] for molecule in molecules_valid
    ]
    distances = []
    for index in range(1, len(fingerprints)):
        similarity_scores = BulkTanimotoSimilarity(
            fingerprints[index],
            fingerprints[:index]
        )
        distances.extend([
            1 - similarity_score for similarity_score in similarity_scores
        ])
    clusters = Butina.ClusterData(
        distances,
        len(fingerprints),
        0.7,
        isDistData=True
    )
    for cluster_id, members in enumerate(clusters):
        for index in members:
            molecules_valid[index][CALCULATED_FIELDS.cluster.name] = cluster_id

def plot_graph(
        molecules_valid: list[dict],
        output_dir: str = OUTPUT_DIR,
        plot_name: str = OUTPUT_PLOT_NAME
) -> None:
    """Creates layout and draws a graph using Faerun library."""
    fingerprints = np.array(
        [
            list(molecule[CALCULATED_FIELDS.fingerprint.name]) for molecule in molecules_valid
        ], dtype=np.uint8
    )
    x, y, s, t = TMAP(metric="jaccard", n_neighbors=10).fit_transform(fingerprints)
    for molecule, xi, yi in zip(molecules_valid, x, y):
        molecule[CALCULATED_FIELDS.x.name] = xi
        molecule[CALCULATED_FIELDS.y.name] = yi

    f = Faerun(view="front", coords=False, clear_color="#FFFFFF")
    
    plot_fields_names = [field.name for field in OUTPUT_PLOT_FIELDS]
    required_fields_names = [
        field.name for field in vars(REQUIRED_FIELDS).values()
    ]
    f.add_scatter(
        name=plot_name, 
        data={
            "x": x,
            "y": y,
            "c": [
                [row[field_name] for row in molecules_valid] for field_name in plot_fields_names
            ], 
            "labels": [
                f"{'__'.join([row[field_name] for field_name in required_fields_names[::-1]])}" for row in molecules_valid
            ]
        },
        shader="smoothCircle",
        point_scale=10, colormap=["tab20", "viridis", "plasma"],
        categorical=[True, False, False],
        series_title=plot_fields_names,
        has_legend=True,
        legend_title=plot_fields_names
    )
    f.add_tree(
        name=f"{plot_name}_tree",
        data={"from": s, "to": t},
        point_helper=plot_name,
        color="#222222",
    )
    f.plot(plot_name, path=output_dir, template=REQUIRED_FIELDS.smiles.name)

def filter_output_fields(molecules: list[dict]) -> list[dict]:
    """Filters record info only to required fields."""
    return [
        {field.name: molecule[field.name] for field in OUTPUT_VALID.fields}
        for molecule in molecules
    ]

def save(
        values: list[dict],
        file_path: str
) -> None:
    """Saves data to a specified file."""
    with open(file_path, "w", newline="", encoding="utf-8") as output_file:
        if values:
            writer = csv.DictWriter(
                output_file,
                fieldnames=values[0].keys()
            )
            writer.writeheader()
            writer.writerows(values)
            print(f"{file_path}\tsaved")

def run() -> None:
    """
    Orchestrates the pipeline.
    """
    molecules_valid, molecules_invalid = update_table(INPUT.path)
    if any([molecules_valid, molecules_invalid]):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        if molecules_valid:
            print_statistics(molecules_valid, molecules_invalid)
            clusterize(molecules_valid)
            plot_graph(molecules_valid)
            molecules_valid_filtered = filter_output_fields(molecules_valid)
            molecules_invalid_filtered = filter_output_fields(molecules_invalid)
            save(molecules_valid_filtered, OUTPUT_VALID.path)
        if molecules_invalid:
            save(molecules_invalid_filtered, OUTPUT_INVALID.path)


if __name__ == "__main__":
    run()
