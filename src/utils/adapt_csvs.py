import pandas as pd
import json
from sklearn.model_selection import train_test_split
import yaml
import re
from typing import Dict, List
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
config_path = ROOT_DIR / "configs" / "setup.yaml"

def adapt_main_csv(
    input_csv: str,
    output_csv: str,
    breed_json: str
    ) -> Dict[str, int]:
    """
    Adapats the main csv of PetFace dogs to a csv with columns 
    individual and breed. Saves the dictionary used as a json.

    Parameters
    ----------
    input_csv: str
        Path to the original csv
    output_csv: str
        Path to save the new csv generated
    breed_json: str
        Path to save the breed/key dictionary

    Returns
    -------
    dict[str, int]:
        Dictionary that maps a breed to a integer value
    """
    dog_df = pd.read_csv(input_csv)

    breed_dict = {}
    i = 0

    for breed in dog_df['Breed'].unique():
        breed_dict[breed] = i
        i += 1

    dog_df = dog_df.drop(columns='Gender')

    dog_df['Breed'] = dog_df['Breed'].map(breed_dict)

    dog_df.to_csv(output_csv, index=False)
    print(f"Breed CSV created at {output_csv}.")

    with open(breed_json, "w") as file:
        json.dump(breed_dict, file)
        print(f"Breed dictionary saved at {breed_json}")

    return breed_dict

def adapt_csv(
    breed_csv: str,
    input_csv: str,
    output_csv: str
    ) -> None:
    """
    Adapts the other csvs of PetFace (train, test and val) to 
    correspond to breeds.

    Parameters
    ----------
    breed_csv: str
        Path to the main csv who maps a dog to a breed
    input_csv: str
        Path to the csv to adapt
    output_csv:
        Path to save the new csv
    """
    df = pd.read_csv(input_csv)
    dog_df = pd.read_csv(breed_csv)

    breed_col = []

    for row in df.itertuples():
        sp = int(re.split('/|\.', row.filename)[-3])
        value = dog_df.loc[dog_df.Name == sp, 'Breed'].item()
        breed_col.append(value)

    try:
        df = df.drop(columns='label')
    except:
        pass

    df['breed'] = breed_col
    
    df = df.rename(columns={'breed': 'label'})
    df.to_csv(output_csv, index=False)
    print(f"Data CSV created at {output_csv}")

def create_experiment_csvs(
    train_csv: str,
    val_csv: str,
    test_csv: str,
    out_big_csv: str,
    out_train_csv: str,
    out_val_csv: str,
    out_test_csv: str,
    mixed_breed_csv: str,
    train_split: float,
    test_val_split: float,
    seed: int
    ) -> None:
    """
    Create a complete dog-breed csv for the experiment.

    Parameters
    ----------
    train_csv: str
    val_csv: str
    test_csv: str
        Paths to the adapted PetFace training, validation and test csvs
    out_big_csv: str
    out_train_csv: str
    out_val_csv: str
    out_test_csv: str
        Paths to the generated csvs
    train_split: float
        Percentage of data to be used as training data
    test_val_split: float
        Percentage of the remaining data to be used as validation
    seed: int
        Random seed for reproducibility
    """
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)

    big_df = pd.concat([train_df, test_df, val_df], ignore_index=True)

    out_test_df, out_train_df = train_test_split(big_df, test_size=train_split, random_state=seed)
    
    out_test_df, out_val_df = train_test_split(out_test_df, test_size=test_val_split, random_state=seed)

    mixed_df = big_df.loc[big_df['label'] == 0]

    big_df.to_csv(out_big_csv, index=False)
    print(f"Complete dog breed csv saved at: {out_big_csv}")
    out_train_df.to_csv(out_train_csv, index=False)
    print(f"Experiment train csv saved at: {out_train_csv}")
    out_test_df.to_csv(out_test_csv, index=False)
    print(f"Experiment test csv saved at: {out_test_csv}")
    out_val_df.to_csv(out_val_csv, index=False)
    print(f"Experiment val csv saved at: {out_val_csv}")
    mixed_df.to_csv(mixed_breed_csv, index=False)
    print(f"Mixed race only csv saved at: {mixed_breed_csv}")


def generate_breed_train_dict(unused_breeds: List[int], config: Dict[str, str]) -> Dict[int, int]:
    """
    breed code -> code in (0..=60)
    """
    train_dict = {}
    breed_dict = {}

    with open(config['breed_json']) as file:
        breed_dict = json.load(file)

    i = 0

    for value in breed_dict.values():
        if value not in unused_breeds:
            train_dict[value] = i
            i += 1

    return train_dict

def trim_data(config: Dict[str, str], min_samples: int = 129, downsample=True) -> None:
    """

    """
    train_df = pd.read_csv(config['exp_train_csv'])
    test_df = pd.read_csv(config['exp_test_csv'])
    val_df = pd.read_csv(config['exp_val_csv'])
    unused_breeds = []

    with open(config['breed_json']) as file:
        breed_dict = json.load(file)

    unused_breeds = [breed_dict['Unknown'], breed_dict['Mixed Breed']]

    train_counts = train_df['label'].value_counts()
    d = train_counts.to_dict()

    for key, value in d.items():
      if value < min_samples:
        unused_breeds.append(key)

    train_dict = generate_breed_train_dict(unused_breeds, config)

    train_df = train_df[~train_df['label'].isin(unused_breeds)]
    test_df = test_df[~test_df['label'].isin(unused_breeds)]
    val_df = val_df[~val_df['label'].isin(unused_breeds)]

    train_df['label'] = train_df['label'].map(train_dict)
    test_df['label'] = test_df['label'].map(train_dict)
    val_df['label'] = val_df['label'].map(train_dict)

    if downsample:
        min_count = train_df['label'].value_counts().min()

    train_df = train_df.groupby('label').sample(n=min_count, random_state=config['seed'])

    train_df.to_csv(config['exp_train_csv'])
    test_df.to_csv(config['exp_test_csv'])
    val_df.to_csv(config['exp_val_csv'])

    with open(config["train_breed_json"], "w") as fp:
        json.dump(train_dict, fp)

    return train_df

def main() -> None:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    print("Adapting the main Dog csv to breeds.")
    adapt_main_csv(config["main_csv"], config["breed_csv"], config["breed_json"])

    print("Adapting PetFace training, test and validation csvs")
    adapt_csv(config["breed_csv"], config["pf_train_csv"], config["train_csv"])
    adapt_csv(config["breed_csv"], config["pf_test_csv"], config["test_csv"])
    adapt_csv(config["breed_csv"], config["pf_val_csv"], config["val_csv"])

    print("Creating custom csvs for the experiment.")
    create_experiment_csvs(
        config["train_csv"],
        config["val_csv"],
        config["test_csv"],
        config["big_csv"],
        config["exp_train_csv"],
        config["exp_val_csv"],
        config["exp_test_csv"],
        config["mixed_breed_csv"],
        config["train_split"],
        config["val_test_split"],
        config["seed"]
    )

    print("Setup complete.")

if __name__ == "__main__":
    main()
