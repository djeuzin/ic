import pandas as pd
import json

def adapt_main_csv(
	input_csv: str,
	output_csv: str,
	breed_json: str
	) -> dict[str, int]:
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
    	passs
	df = df.rename(columns={'breed': 'label'})
	print(f"Data CSV created at {output_csv}")