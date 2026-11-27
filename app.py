from flask import Flask, request, jsonify, render_template, send_file
import joblib
import sqlite3
import pandas as pd
from pathlib import Path
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent


# =====================================================
# LOAD ML MODEL
# =====================================================

model = joblib.load(
    BASE_DIR / "model" / "plant_growth_model.pkl"
)

features = list(
    joblib.load(
        BASE_DIR / "model" / "feature_names.pkl"
    )
)

print("\nMODEL FEATURES:", len(features))


# =====================================================
# LOAD CLEANED DATASET
# =====================================================

dataset_path = BASE_DIR / "cleaned_plant_growth.csv"

if not dataset_path.exists():
    dataset_path = BASE_DIR / "cleaned_plant_growth(1).csv"

if not dataset_path.exists():
    raise FileNotFoundError(
        "Cleaned dataset not found. Check the CSV filename."
    )

plant_data = pd.read_csv(dataset_path)

plant_data.columns = plant_data.columns.str.strip()

if "Plant_ID" not in plant_data.columns:
    raise ValueError("Plant_ID column not found.")

plant_data["Plant_ID"] = (
    plant_data["Plant_ID"]
    .astype(str)
    .str.strip()
)


# =====================================================
# FIELD DEFINITIONS
# =====================================================

numeric_fields = [
    "Height_cm",
    "Leaf_Count",
    "Watering_Amount_ml",
    "Watering_Frequency_days",
    "Room_Temperature_C",
    "Humidity_%",
    "Fertilizer_Amount_ml",
    "Soil_Moisture_%"
]

category_fields = [
    "Soil_Type",
    "Fertilizer_Type",
    "Pest_Severity",
    "Sunlight_Exposure",
    "Pest_Presence"
]


# =====================================================
# DATABASE CREATION
# =====================================================

def create_database():

    conn = sqlite3.connect(BASE_DIR / "plant_data.db")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS plant_predictions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plant_height REAL,
            leaf_count INTEGER,
            temperature REAL,
            humidity REAL,
            soil_moisture REAL,
            predicted_growth REAL,
            prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP

        )
    """)

    cursor = conn.cursor()

    cursor.execute("PRAGMA table_info(plant_predictions)")

    columns = [row[1] for row in cursor.fetchall()]

    new_columns = {
        "plant_name": "TEXT",
        "health_status": "TEXT",
        "watering_recommendation": "TEXT",
        "care_tips": "TEXT"
    }

    for column, data_type in new_columns.items():

        if column not in columns:

            cursor.execute(
                f"ALTER TABLE plant_predictions ADD COLUMN {column} {data_type}"
            )

    conn.commit()
    conn.close()


create_database()


# =====================================================
# CLEAN CATEGORY VALUES
# =====================================================

def clean_category_values(values):

    values = (
        values.dropna()
        .astype(str)
        .str.strip()
    )

    values = values[
        (values != "") &
        (values.str.lower() != "nan")
    ]

    return values


# =====================================================
# GET CATEGORY VALUES
# SUPPORTS NORMAL AND ONE-HOT ENCODED COLUMNS
# =====================================================

def get_category_columns(field):

    prefix = field + "_"

    return [
        column
        for column in plant_data.columns
        if column.startswith(prefix)
    ]


def get_category_counts(rows, field):

    # CASE 1: NORMAL CATEGORY COLUMN

    if field in rows.columns:

        values = clean_category_values(rows[field])

        return values.value_counts()


    # CASE 2: ONE-HOT ENCODED CATEGORY COLUMNS

    encoded_columns = get_category_columns(field)

    if not encoded_columns:

        return pd.Series(dtype="int64")


    encoded_data = rows[encoded_columns].apply(
        pd.to_numeric,
        errors="coerce"
    ).fillna(0)

    counts = encoded_data.sum()

    category_counts = {}

    for column, count in counts.items():

        category_name = column[len(field) + 1:]

        if count > 0:

            category_counts[category_name] = int(count)


    return pd.Series(category_counts, dtype="int64")


def get_category_mode(rows, field):

    counts = get_category_counts(rows, field)

    if counts.empty:

        return None

    maximum = counts.max()

    # Select first category in dataset/model column order
    # when multiple categories have the same frequency.

    for category, count in counts.items():

        if count == maximum:

            return str(category)

    return None


def get_available_categories(field):

    counts = get_category_counts(plant_data, field)

    return [
        str(category)
        for category in counts.index.tolist()
    ]


# =====================================================
# PLANT HEALTH STATUS
# =====================================================

def get_health_status(data):

    score = 100

    moisture = float(data["Soil_Moisture_%"])
    temperature = float(data["Room_Temperature_C"])
    humidity = float(data["Humidity_%"])

    pest = str(data["Pest_Presence"]).strip()

    severity = str(
        data["Pest_Severity"]
    ).strip().lower()


    if moisture < 20:
        score -= 25

    elif moisture > 80:
        score -= 10


    if temperature < 15 or temperature > 35:
        score -= 10


    if humidity < 30 or humidity > 80:
        score -= 10


    if pest.lower() != "no pest":
        score -= 20


    if severity == "high":
        score -= 20

    elif severity == "moderate":
        score -= 10

    elif severity == "low":
        score -= 5


    if score >= 70:
        status = "Healthy"

    elif score >= 40:
        status = "Moderate"

    else:
        status = "Poor"


    return status, score


# =====================================================
# SMART WATERING RECOMMENDATION
# =====================================================

def get_watering_recommendation(data):

    moisture = float(data["Soil_Moisture_%"])

    amount = float(data["Watering_Amount_ml"])

    frequency = int(
        float(data["Watering_Frequency_days"])
    )


    if moisture < 30:

        recommendation = (
            f"Soil moisture is low. Check the soil and consider "
            f"watering using the estimated amount of {amount} ml."
        )

    elif moisture > 70:

        recommendation = (
            "Soil moisture is high. Avoid watering immediately. "
            "Check the soil again before the next watering."
        )

    else:

        recommendation = (
            f"Soil moisture is in a moderate range. Follow the "
            f"estimated watering schedule of every {frequency} days "
            f"and check the soil before watering."
        )


    return recommendation


# =====================================================
# PLANT CARE TIPS
# =====================================================

def get_care_tips(data):

    tips = []

    sunlight = str(data["Sunlight_Exposure"])

    fertilizer = str(data["Fertilizer_Type"])

    pest = str(data["Pest_Presence"])

    moisture = float(data["Soil_Moisture_%"])


    if "low light" in sunlight.lower():

        tips.append(
            "Keep the plant in a suitable brighter location if its species requires more light."
        )

    elif "full sun" in sunlight.lower():

        tips.append(
            "Monitor the leaves for signs of excessive direct sunlight."
        )

    else:

        tips.append(
            "Maintain the current sunlight conditions and observe the plant."
        )


    if moisture < 30:

        tips.append(
            "Check soil moisture regularly because the soil is relatively dry."
        )

    elif moisture > 70:

        tips.append(
            "Avoid overwatering and ensure proper drainage."
        )

    else:

        tips.append(
            "Continue monitoring soil moisture before watering."
        )


    if fertilizer.lower() == "no fertilizer":

        tips.append(
            "Check whether the plant needs fertilizer according to its species and growth stage."
        )

    else:

        tips.append(
            "Use fertilizer carefully and follow the product instructions."
        )


    if pest.lower() != "no pest":

        tips.append(
            f"Pest detected: {pest}. Inspect the leaves and stems for pest damage."
        )

    else:

        tips.append(
            "No pest was recorded. Continue checking leaves and stems regularly."
        )


    return tips


# =====================================================
# HOME PAGE
# =====================================================

@app.route("/")
def home():

    return render_template("index.html")


# =====================================================
# GET CATEGORIES
# =====================================================

@app.route("/categories", methods=["GET"])
def get_categories():

    categories = {}

    for field in category_fields:

        categories[field] = get_available_categories(field)

    return jsonify(categories)


# =====================================================
# ESTIMATE PLANT DETAILS
# =====================================================

@app.route("/estimate-details", methods=["POST"])
def estimate_details():

    data = request.get_json(silent=True) or {}

    plant_name = str(
        data.get("plant_name", "")
    ).strip()


    if not plant_name:

        return jsonify({
            "success": False,
            "error": "Please enter plant name"
        }), 400


    # FIND PLANT RECORDS

    plant_rows = plant_data[
        plant_data["Plant_ID"].str.casefold()
        == plant_name.casefold()
    ]


    if plant_rows.empty:

        return jsonify({
            "success": False,
            "error": "Plant not found in dataset"
        }), 404


    estimated_details = {}

    category_sources = {}


    # -------------------------------------------------
    # NUMERIC DETAILS USING MEDIAN
    # -------------------------------------------------

    for field in numeric_fields:

        if field in plant_rows.columns:

            values = pd.to_numeric(
                plant_rows[field],
                errors="coerce"
            )

            value = values.median()

            if pd.notna(value):

                estimated_details[field] = round(
                    float(value),
                    2
                )


    # -------------------------------------------------
    # CATEGORICAL DETAILS
    # NORMAL + ONE-HOT ENCODED DATA
    # -------------------------------------------------

    for field in category_fields:

        # FIRST: PLANT-SPECIFIC MODE

        estimated_value = get_category_mode(
            plant_rows,
            field
        )


        if estimated_value is not None:

            category_sources[field] = (
                "Plant-specific dataset"
            )


        else:

            # SECOND: COMPLETE DATASET MODE

            estimated_value = get_category_mode(
                plant_data,
                field
            )

            if estimated_value is None:

                print("Category unavailable:", field)

                continue

            category_sources[field] = (
                "Complete dataset"
            )


        estimated_details[field] = estimated_value


    # DEBUG OUTPUT

    print("\n================================")
    print("PLANT NAME:", plant_name)
    print("RECORD COUNT:", len(plant_rows))
    print("\nESTIMATED DETAILS:")
    print(estimated_details)
    print("\nCATEGORY SOURCES:")
    print(category_sources)
    print("================================")


    # CHECK ALL FIVE CATEGORY FIELDS

    missing_categories = [
        field
        for field in category_fields
        if field not in estimated_details
    ]


    if missing_categories:

        return jsonify({

            "success": False,

            "error": (
                "Unable to estimate categories: "
                + ", ".join(missing_categories)
            ),

            "estimated_details": estimated_details

        }), 400


    return jsonify({

        "success": True,

        "plant_name": plant_name,

        "estimated_details": estimated_details,

        "data": estimated_details,

        "details": estimated_details,

        "category_sources": category_sources,

        "record_count": len(plant_rows),

        "source": (
            "Cleaned dataset: plant-specific median and mode "
            "with complete dataset fallback"
        )

    })


# =====================================================
# PREDICT NEW GROWTH
# =====================================================

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)


    if not data:

        return jsonify({
            "error": "No input data received"
        }), 400


    plant_name = str(
        data.get("plant_name", "")
    ).strip()


    if not plant_name:

        return jsonify({
            "error": "Please enter plant name"
        }), 400


    input_data = {
        feature: 0
        for feature in features
    }


    # -------------------------------------------------
    # NUMERIC INPUTS
    # -------------------------------------------------

    for field in numeric_fields:

        if field not in data:

            return jsonify({
                "error": "Missing field: " + field
            }), 400


        try:

            input_data[field] = float(data[field])

        except (ValueError, TypeError):

            return jsonify({
                "error": "Invalid numeric value: " + field
            }), 400


    # -------------------------------------------------
    # CATEGORICAL INPUTS
    # -------------------------------------------------

    for field in category_fields:

        if field not in data:

            return jsonify({
                "error": "Missing field: " + field
            }), 400


        selected_value = str(
            data[field]
        ).strip()


        # GET VALID CATEGORIES
        # SUPPORTS ONE-HOT ENCODED DATASET

        available_values = get_available_categories(field)


        matching_values = [
            value
            for value in available_values
            if value.casefold() == selected_value.casefold()
        ]


        if not matching_values:

            return jsonify({
                "error": (
                    "Invalid category for "
                    + field
                    + ": "
                    + selected_value
                )
            }), 400


        actual_value = matching_values[0]


        # FIND MATCHING TRAINED MODEL FEATURE

        prefix = field + "_"

        matching_feature = None


        for feature in features:

            if feature.startswith(prefix):

                model_category = feature[len(prefix):]

                if model_category.casefold() == actual_value.casefold():

                    matching_feature = feature

                    break


        # SET ONE-HOT VALUE

        if matching_feature is not None:

            input_data[matching_feature] = 1

        else:

            return jsonify({
                "error": (
                    "Category is not available in trained model: "
                    + field
                    + " - "
                    + actual_value
                )
            }), 400


    # -------------------------------------------------
    # PREPARE MODEL INPUT
    # -------------------------------------------------

    df = pd.DataFrame(
        [input_data],
        columns=features
    )


    # -------------------------------------------------
    # ML PREDICTION
    # -------------------------------------------------

    prediction = model.predict(df)

    predicted_growth = round(
        float(prediction[0]),
        2
    )


    # -------------------------------------------------
    # HEALTH AND CARE FEATURES
    # -------------------------------------------------

    health_status, health_score = get_health_status(data)

    watering_recommendation = get_watering_recommendation(data)

    care_tips = get_care_tips(data)


    # -------------------------------------------------
    # SAVE TO DATABASE
    # -------------------------------------------------

    conn = sqlite3.connect(BASE_DIR / "plant_data.db")

    cursor = conn.cursor()


    cursor.execute("""

        INSERT INTO plant_predictions

        (
            plant_height,
            leaf_count,
            temperature,
            humidity,
            soil_moisture,
            predicted_growth,
            plant_name,
            health_status,
            watering_recommendation,
            care_tips
        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

    """, (

        float(data["Height_cm"]),

        int(float(data["Leaf_Count"])),

        float(data["Room_Temperature_C"]),

        float(data["Humidity_%"]),

        float(data["Soil_Moisture_%"]),

        predicted_growth,

        plant_name,

        health_status,

        watering_recommendation,

        " | ".join(care_tips)

    ))


    prediction_id = cursor.lastrowid

    conn.commit()
    conn.close()


    return jsonify({

        "success": True,

        "id": prediction_id,

        "prediction_id": prediction_id,

        "predicted_growth": predicted_growth,

        "predicted_new_growth_count": predicted_growth,

        "plant_name": plant_name,

        "health_status": health_status,

        "health_score": health_score,

        "watering_recommendation": watering_recommendation,

        "care_tips": care_tips

    })


# =====================================================
# PREDICTION HISTORY
# =====================================================

@app.route("/history")
def history():

    plant_name = request.args.get(
        "plant_name",
        ""
    ).strip()


    conn = sqlite3.connect(BASE_DIR / "plant_data.db")

    cursor = conn.cursor()


    if plant_name:

        cursor.execute("""

            SELECT *

            FROM plant_predictions

            WHERE plant_name COLLATE NOCASE LIKE ?

            ORDER BY id DESC

        """, ("%" + plant_name + "%",))


    else:

        cursor.execute("""

            SELECT *

            FROM plant_predictions

            ORDER BY id DESC

        """)


    records = cursor.fetchall()

    conn.close()

    return jsonify(records)


# =====================================================
# GROWTH COMPARISON
# =====================================================

@app.route("/growth-comparison")
def growth_comparison():

    plant_name = request.args.get(
        "plant_name",
        ""
    ).strip()


    if not plant_name:

        return jsonify({
            "error": "Please provide plant name"
        }), 400


    conn = sqlite3.connect(BASE_DIR / "plant_data.db")

    cursor = conn.cursor()


    cursor.execute("""

        SELECT id, predicted_growth, prediction_date

        FROM plant_predictions

        WHERE plant_name COLLATE NOCASE = ?

        ORDER BY id DESC

        LIMIT 2

    """, (plant_name,))


    records = cursor.fetchall()

    conn.close()


    if len(records) < 2:

        return jsonify({

            "success": False,

            "message": (
                "At least two predictions are required for comparison."
            ),

            "records": records

        })


    latest = records[0]

    previous = records[1]


    difference = round(
        float(latest[1]) - float(previous[1]),
        2
    )


    return jsonify({

        "success": True,

        "plant_name": plant_name,

        "latest_prediction": latest[1],

        "previous_prediction": previous[1],

        "latest_growth": latest[1],

        "previous_growth": previous[1],

        "difference": difference,

        "growth_difference": difference,

        "latest_date": latest[2],

        "previous_date": previous[2]

    })


# =====================================================
# DOWNLOAD PDF REPORT
# =====================================================

@app.route("/download-report/<int:prediction_id>")
def download_report(prediction_id):

    conn = sqlite3.connect(BASE_DIR / "plant_data.db")

    cursor = conn.cursor()


    cursor.execute("""

        SELECT *

        FROM plant_predictions

        WHERE id = ?

    """, (prediction_id,))


    record = cursor.fetchone()

    conn.close()


    if not record:

        return jsonify({
            "error": "Prediction record not found"
        }), 404


    pdf_buffer = BytesIO()

    pdf = canvas.Canvas(
        pdf_buffer,
        pagesize=A4
    )


    width, height = A4

    y = height - 60


    pdf.setFont("Helvetica-Bold", 18)

    pdf.drawString(
        50,
        y,
        "Smart Plant Growth Prediction Report"
    )

    y -= 40


    pdf.setFont("Helvetica", 11)


    report_lines = [

        f"Prediction ID: {record[0]}",

        f"Plant Name: {record[8] or '--'}",

        f"Plant Height: {record[1]} cm",

        f"Leaf Count: {record[2]}",

        f"Temperature: {record[3]} C",

        f"Humidity: {record[4]} %",

        f"Soil Moisture: {record[5]} %",

        f"Predicted New Growth Count: {record[6]}",

        f"Prediction Date: {record[7]}",

        f"Plant Health Status: {record[9] or '--'}",

        "",

        "Watering Recommendation:",

        record[10] or "--",

        "",

        "Plant Care Tips:"

    ]


    for line in report_lines:

        if y < 70:

            pdf.showPage()

            y = height - 60

            pdf.setFont("Helvetica", 11)


        pdf.drawString(
            50,
            y,
            str(line)[:110]
        )

        y -= 22


    tips = (record[11] or "").split(" | ")


    for tip in tips:

        if y < 70:

            pdf.showPage()

            y = height - 60

            pdf.setFont("Helvetica", 11)


        pdf.drawString(
            60,
            y,
            "- " + tip[:100]
        )

        y -= 22


    pdf.save()

    pdf_buffer.seek(0)


    return send_file(

        pdf_buffer,

        as_attachment=True,

        download_name=f"plant_report_{prediction_id}.pdf",

        mimetype="application/pdf"

    )


# =====================================================
# RUN FLASK APPLICATION
# =====================================================

if __name__ == "__main__":

    app.run(debug=True)
