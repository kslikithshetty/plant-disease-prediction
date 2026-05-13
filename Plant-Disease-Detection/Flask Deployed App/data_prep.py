import pandas as pd
import requests
import os
import re

# Given 38 classes
classes = [
'Apple___Apple_scab',
'Apple___Black_rot',
'Apple___Cedar_apple_rust',
'Apple___healthy',
'Blueberry___healthy',
'Cherry_(including_sour)__*Powdery_mildew',
'Cherry*(including_sour)__*healthy',
'Corn*(maize)__*Cercospora_leaf_spot Gray_leaf_spot',
'Corn*(maize)_**Common_rust*',
'Corn*(maize)__*Northern_Leaf_Blight',
'Corn*(maize)***healthy',
'Grape___Black_rot',
'Grape___Esca*(Black_Measles)',
'Grape___Leaf_blight*(Isariopsis_Leaf_Spot)',
'Grape___healthy',
'Orange___Haunglongbing*(Citrus_greening)',
'Peach___Bacterial_spot',
'Peach___healthy',
'Pepper,_bell___Bacterial_spot',
'Pepper,_bell___healthy',
'Potato___Early_blight',
'Potato___Late_blight',
'Potato___healthy',
'Raspberry___healthy',
'Soybean___healthy',
'Squash___Powdery_mildew',
'Strawberry___Leaf_scorch',
'Strawberry___healthy',
'Tomato___Bacterial_spot',
'Tomato___Early_blight',
'Tomato___Late_blight',
'Tomato___Leaf_Mold',
'Tomato___Septoria_leaf_spot',
'Tomato___Spider_mites Two-spotted_spider_mite',
'Tomato___Target_Spot',
'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
'Tomato___Tomato_mosaic_virus',
'Tomato___healthy'
]

def clean_name(name):
    name = name.replace('*', '_')
    name = name.replace('_(including_sour)', '')
    name = name.replace('*(including_sour)', '')
    name = name.replace('_(maize)', '')
    name = name.replace('*(maize)', '')
    name = name.replace(',_bell', '_bell')
    name = name.replace('___Tomato_Yellow_Leaf_Curl_Virus', '___Yellow_Leaf_Curl')
    name = name.replace('___Tomato_mosaic_virus', '___Mosaic_virus')
    
    # Lowercase, remove spaces, commas, brackets
    name = name.lower()
    name = name.replace(' ', '')
    name = name.replace(',', '')
    name = name.replace('(', '').replace(')', '')
    name = name.replace('[', '').replace(']', '')
    # remove duplicate underscores
    name = re.sub(r'_+', '_', name)
    return name.strip('_')

# Mappings
# Since original CSVs might have 'Apple : Scab' we should create a manual mapping 
# if the cleaning doesn't perfectly align, or we can just try to match them.

d_df = pd.read_csv('disease_info.csv', encoding='cp1252')
s_df = pd.read_csv('supplement_info.csv', encoding='cp1252')

os.makedirs('static/disease_images', exist_ok=True)
os.makedirs('static/supplements', exist_ok=True)

def download_image(url, save_path):
    try:
        if pd.isna(url): return False
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(response.content)
            return True
    except Exception as e:
        pass
    return False

# Process disease_info.csv
print("Processing disease images...")
for idx, row in d_df.iterrows():
    url = row['image_url']
    if pd.notna(url):
        # We can use the index to ensure unique local names
        ext = url.split('.')[-1]
        if len(ext) > 4 or not ext.isalpha():
            ext = 'jpg' # fallback extension
        save_path = f"static/disease_images/disease_{idx}.{ext}"
        success = download_image(url, save_path)
        if success:
            d_df.at[idx, 'image_url'] = f"/static/disease_images/disease_{idx}.{ext}"
            print(f"Successfully downloaded disease image {idx}")
        else:
            print(f"Failed to download disease image {idx}")

# Process supplement_info.csv
print("Processing supplement images...")
for idx, row in s_df.iterrows():
    url = row['supplement image']
    if pd.notna(url):
        ext = url.split('.')[-1]
        if len(ext) > 4 or not ext.isalpha():
            ext = 'jpg' # fallback extension
        save_path = f"static/supplements/supp_{idx}.{ext}"
        success = download_image(url, save_path)
        if success:
            s_df.at[idx, 'supplement image'] = f"/static/supplements/supp_{idx}.{ext}"
            print(f"Successfully downloaded supplement image {idx}")
        else:
            print(f"Failed to download supplement image {idx}")

# Save updated CSVs
d_df.to_csv('disease_info.csv', index=False, encoding='cp1252')
s_df.to_csv('supplement_info.csv', index=False, encoding='cp1252')
print("Finished updating CSV files.")
