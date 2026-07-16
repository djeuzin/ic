import pandas as pd
import json

def adapt_main_csv(
	input_csv: str,
	output_csv: str,
	breed_json: str
	) -> dict[str, int]:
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

	dog_df.drop(columns='Gender')

	dog_df['Breed'] = dog_df['Breed'].map(breed_dict)

	dog_df.to_csv(output_csv, index=False)
	print(f"Breed CSV created at {output_csv}.")

	with open(breed_json, "w") as file:
		json.dump(breed_dict, file)
		print(f"Breed dictionary saved at {breed_json}")

	return breed_dict

def adapt_csv(
	main_csv: str,
	input_csv: str,
	output_csv: str
	) -> None:
	"""
	Adapts the other csvs of PetFace (train, test and val) to 
	correspond to breeds.

	Parameters
	----------
	main_csv: str
		Path to the main csv who maps a dog to a breed
	input_csv: str
		Path to the csv to adapt
	output_csv:
		Path to save the new csv
	"""
	df = pd.read_csv(input_csv)
	dog_df = pd.read_csv(main_csv)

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