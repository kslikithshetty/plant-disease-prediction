import pandas as pd
import os
import re
from PIL import Image, ImageDraw, ImageFont

def normalize_name(name):
    name = str(name)
    name = name.replace('*', '')
    # apply specific rules
    name = name.replace('Cherry_(including_sour)', 'Cherry')
    name = name.replace('Corn_(maize)', 'Corn')
    name = name.replace('Pepper,_bell', 'Pepper_bell')
    name = name.replace('Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Yellow_Leaf_Curl')
    name = name.replace('Tomato___Tomato_mosaic_virus', 'Tomato___Mosaic_virus')
    
    # general cleaned matching rule
    name = name.lower()
    name = re.sub(r'\s+', '', name)
    name = name.replace(',', '')
    name = name.replace('(', '').replace(')', '')
    name = name.replace('_', '')
    return name

def create_placeholder(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        img = Image.new('RGB', (300, 300), color = (73, 109, 137))
        d = ImageDraw.Draw(img)
        d.text((10,150), text, fill=(255,255,0))
        img.save(path)

# Load CSVs
try:
    disease_df = pd.read_csv('disease_info.csv', encoding='cp1252', on_bad_lines='skip')
    supp_df = pd.read_csv('supplement_info.csv', encoding='cp1252', on_bad_lines='skip')
except Exception as e:
    print(f"Error loading CSVs: {e}")
    exit(1)

# Normalize names for matching
disease_df['cleaned_name'] = disease_df['disease_name'].apply(normalize_name)
supp_df['cleaned_name'] = supp_df['disease_name'].apply(normalize_name)

# Ensure all image paths exist
for img_url in disease_df['image_url'].dropna():
    if str(img_url).strip():
        # url is likely /static/something. remove leading slash
        local_path = str(img_url).strip().lstrip('/')
        create_placeholder(local_path, "Disease Image")

for img_url in supp_df['supplement image'].dropna():
    if str(img_url).strip():
        local_path = str(img_url).strip().lstrip('/')
        create_placeholder(local_path, "Supplement Image")

disease_df.to_csv('disease_info_fixed.csv', index=False)
supp_df.to_csv('supplement_info_fixed.csv', index=False)
print("Data fixed and placeholder images created.")
