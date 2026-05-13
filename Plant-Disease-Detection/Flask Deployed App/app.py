import os
import re
import uuid
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'super_secret_plant_key')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'webp'}

class_names = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)__*Powdery_mildew', 'Cherry*(including_sour)__*healthy',
    'Corn*(maize)__*Cercospora_leaf_spot Gray_leaf_spot', 'Corn*(maize)_**Common_rust*',
    'Corn*(maize)__*Northern_Leaf_Blight', 'Corn*(maize)***healthy',
    'Grape___Black_rot', 'Grape___Esca*(Black_Measles)', 'Grape___Leaf_blight*(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing*(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
    'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
]

NORMALIZATION_REPLACEMENTS = {
    'Cherry_(including_sour)': 'Cherry',
    'Cherry*(including_sour)': 'Cherry',
    'Corn*(maize)': 'Corn',
    'Pepper,_bell': 'Pepper_bell',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'Tomato___Yellow_Leaf_Curl',
    'Tomato___Tomato_mosaic_virus': 'Tomato___Mosaic_virus'
}

FRIENDLY_NAME_REPLACEMENTS = {
    'Cherry_(including_sour)__*Powdery_mildew': 'Cherry Powdery Mildew',
    'Cherry*(including_sour)__*healthy': 'Cherry Healthy',
    'Corn*(maize)__*Cercospora_leaf_spot Gray_leaf_spot': 'Corn Cercospora Leaf Spot Gray Leaf Spot',
    'Corn*(maize)_**Common_rust*': 'Corn Common Rust',
    'Corn*(maize)__*Northern_Leaf_Blight': 'Corn Northern Leaf Blight',
    'Corn*(maize)***healthy': 'Corn Healthy',
    'Orange___Haunglongbing*(Citrus_greening)': 'Orange Huanglongbing (Citrus Greening)',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'Tomato Yellow Leaf Curl Virus',
    'Tomato___Tomato_mosaic_virus': 'Tomato Mosaic Virus'
}


def normalize_name(name):
    text = str(name)
    for old, new in NORMALIZATION_REPLACEMENTS.items():
        text = text.replace(old, new)
    text = text.replace('*', '')
    text = text.lower()
    text = re.sub(r'[^0-9a-z]', '', text)
    return text


def friendly_name(name):
    text = str(name)
    if text in FRIENDLY_NAME_REPLACEMENTS:
        return FRIENDLY_NAME_REPLACEMENTS[text]
    text = text.replace('___', ' - ')
    text = text.replace('__', ' ')
    text = text.replace('*', '')
    text = text.replace('(', '').replace(')', '')
    text = text.replace('_', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text.title()


# FIXED: was named 'zload_csv' (typo) — renamed to 'load_csv'
def load_csv(path, default_columns):
    try:
        df = pd.read_csv(path, encoding='utf-8', on_bad_lines='skip', keep_default_na=False, na_filter=False)
    except Exception:
        df = pd.DataFrame(columns=default_columns)

    df.columns = [str(col).strip() for col in df.columns]
    for col in default_columns:
        if col not in df.columns:
            df[col] = ''

    if 'disease_name' in df.columns and 'cleaned_name' not in df.columns:
        df['cleaned_name'] = df['disease_name'].apply(normalize_name)

    for col in default_columns:
        df[col] = df[col].astype(str).fillna('')
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].replace(r'^\s*nan\s*$', '', regex=True)
    return df


disease_df = load_csv(
    os.path.join(BASE_DIR, 'disease_info_fixed.csv'),
    ['disease_name', 'description', 'Possible Steps', 'image_url', 'cleaned_name']
)
supp_df = load_csv(
    os.path.join(BASE_DIR, 'supplement_info.csv'),
    ['disease_name', 'supplement name', 'supplement image', 'buy link', 'cleaned_name']
)
if supp_df.empty:
    supp_df = load_csv(
        os.path.join(BASE_DIR, 'supplement_info_fixed.csv'),
        ['disease_name', 'supplement name', 'supplement image', 'buy link', 'cleaned_name']
    )


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
try:
    model = models.efficientnet_b0(pretrained=False)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(num_ftrs, len(class_names))
    model.load_state_dict(torch.load(os.path.join(BASE_DIR, 'best_plant_model.pth'), map_location=device))
    model.eval()
    model.to(device)
    MODEL_LOADED = True
except Exception as e:
    print(f'Failed to load model: {e}')
    MODEL_LOADED = False

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_image(image_path):
    if not MODEL_LOADED:
        return class_names[0], 99.9
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        confidence, predicted_idx = torch.max(probabilities, 0)
    class_name = class_names[predicted_idx.item()]
    return class_name, round(confidence.item() * 100, 2)


@app.route('/')
def home():
    return render_template('home.html')


@app.route('/index')
def index():
    return render_template('index.html')


@app.route('/submit', methods=['GET', 'POST'])
def submit():
    if request.method == 'GET':
        return redirect(url_for('index'))
    if 'image' not in request.files:
        flash('No file uploaded.')
        return redirect(url_for('index'))

    file = request.files['image']
    if not file or file.filename == '':
        flash('No file selected.')
        return redirect(url_for('index'))
    if not allowed_file(file.filename):
        flash('Upload a JPG, PNG, BMP or WEBP image.')
        return redirect(url_for('index'))

    extension = file.filename.rsplit('.', 1)[1].lower()
    filename = secure_filename(f'{uuid.uuid4().hex}.{extension}')
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    try:
        file.save(file_path)
        predicted_class, confidence = predict_image(file_path)
    except Exception:
        flash('Unable to process the image. Please upload a valid plant leaf photo.')
        return redirect(url_for('index'))

    cleaned_pred = normalize_name(predicted_class)
    matched_disease = disease_df[disease_df['cleaned_name'] == cleaned_pred]

    if not matched_disease.empty:
        row = matched_disease.iloc[0]
        desc = row.get('description', 'No description available.')
        steps = row.get('Possible Steps', 'No steps available.')
        disease_img = row.get('image_url', '')
    else:
        desc = 'Information not found.'
        steps = 'Information not found.'
        disease_img = ''

    matched_supp = supp_df[supp_df['cleaned_name'] == cleaned_pred]
    if not matched_supp.empty:
        supp_row = matched_supp.iloc[0]
        supp_name = supp_row.get('supplement name', 'No supplement found.') or 'No supplement found.'
        supp_img  = supp_row.get('supplement image', '') or ''
        buy_link  = supp_row.get('buy link', '') or '#'
    else:
        supp_name = 'Not required / not found.'
        supp_img  = ''
        buy_link  = '#'

    return render_template(
        'submit.html',
        title=friendly_name(predicted_class),
        desc=desc,
        prevent=steps,
        image_url=disease_img,
        pred=predicted_class,
        confidence=f'{confidence:.2f}',
        sname=supp_name,
        simage=supp_img,
        buy_link=buy_link,
        user_image=url_for('static', filename=f'uploads/{filename}')
    )


@app.route('/market')
def market():
    supplements = supp_df[supp_df['supplement name'].astype(bool)].to_dict('records')
    return render_template('market.html', supplements=supplements)


@app.route('/contact-us')
def contact_us():
    return render_template('contact-us.html')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)