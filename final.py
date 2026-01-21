import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pandas as pd

# =================================================
# LOAD MODEL
# =================================================
model = tf.keras.models.load_model("food101_model.keras", compile=False)
IMG_SIZE = 224

# =================================================
# LOAD EXTERNAL CSS
# =================================================
def load_css():
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.set_page_config(page_title="AI Health Assistant", page_icon="🏥", layout="wide")
load_css()

# =================================================
# FOOD CLASS NAMES
# =================================================
class_names = [
    'apple_pie','baby_back_ribs','baklava','beef_carpaccio','beef_tartare',
    'beet_salad','beignets','bibimbap','bread_pudding','breakfast_burrito',
    'bruschetta','caesar_salad','cannoli','caprese_salad','carrot_cake',
    'ceviche','cheesecake','cheese_plate','chicken_curry','chicken_quesadilla',
    'chicken_wings','chocolate_cake','chocolate_mousse','churros','clam_chowder',
    'club_sandwich','crab_cakes','creme_brulee','croque_madame','cup_cakes',
    'deviled_eggs','donuts','dumplings','edamame','eggs_benedict',
    'escargots','falafel','filet_mignon','fish_and_chips','foie_gras',
    'french_fries','french_onion_soup','french_toast','fried_calamari',
    'fried_rice','frozen_yogurt','garlic_bread','gnocchi','greek_salad',
    'grilled_cheese_sandwich','grilled_salmon','guacamole','gyoza',
    'hamburger','hot_and_sour_soup','hot_dog','huevos_rancheros','hummus',
    'ice_cream','lasagna','lobster_bisque','lobster_roll_sandwich',
    'macaroni_and_cheese','macarons','miso_soup','mussels','nachos',
    'omelette','onion_rings','oysters','pad_thai','paella','pancakes',
    'panna_cotta','peking_duck','pho','pizza','pork_chop','poutine',
    'prime_rib','pulled_pork_sandwich','ramen','ravioli','red_velvet_cake',
    'risotto','samosa','sashimi','scallops','seaweed_salad','shrimp_and_grits',
    'spaghetti_bolognese','spaghetti_carbonara','spring_rolls','steak',
    'strawberry_shortcake','sushi','tacos','takoyaki','tiramisu',
    'tuna_tartare','waffles'
]

# =================================================
# FUNCTIONS
# =================================================
def get_calories(food):
    food = food.lower()

    # ----------------------------
    # VERY HIGH CALORIE (fried, cheesy, desserts)
    # ~300–350 kcal per serving (USDA / ICMR)
    # ----------------------------
    if any(x in food for x in [
        "pizza","burger","hamburger","fried","nachos","hot_dog",
        "macaroni_and_cheese","poutine","french_fries",
        "churros","donuts","cake","cheesecake","cup_cakes",
        "red_velvet","tiramisu","waffles","baklava",
        "creme_brulee","panna_cotta","macarons","beignets"
    ]):
        return 320

    # ----------------------------
    # HIGH CALORIE (meat-heavy, creamy, rice/noodle dishes)
    # ~250–300 kcal
    # ----------------------------
    elif any(x in food for x in [
        "lasagna","pad_thai","paella","ramen","pho",
        "spaghetti","ravioli","gnocchi","risotto",
        "fried_rice","biryani","pulled_pork",
        "prime_rib","filet_mignon","steak",
        "pork_chop","chicken_quesadilla",
        "chicken_wings","fish_and_chips"
    ]):
        return 270

    # ----------------------------
    # MODERATE CALORIE (balanced meals, proteins)
    # ~180–230 kcal
    # ----------------------------
    elif any(x in food for x in [
        "chicken_curry","grilled_salmon","omelette",
        "eggs_benedict","dumplings","falafel",
        "gyoza","samosa","spring_rolls",
        "club_sandwich","croque_madame",
        "huevos_rancheros","shrimp_and_grits",
        "lobster_roll","crab_cakes"
    ]):
        return 210

    # ----------------------------
    # LOW–MODERATE CALORIE (soups, simple carbs)
    # ~130–180 kcal
    # ----------------------------
    elif any(x in food for x in [
        "soup","chowder","miso_soup","hot_and_sour_soup",
        "lobster_bisque","french_onion_soup",
        "pancakes","french_toast","garlic_bread",
        "bruschetta","hummus"
    ]):
        return 160

    # ----------------------------
    # LOW CALORIE (salads, raw/light foods)
    # ~80–130 kcal
    # ----------------------------
    elif any(x in food for x in [
        "salad","beet_salad","greek_salad","caprese_salad",
        "seaweed_salad","ceviche","sashimi",
        "tuna_tartare","oysters","scallops","edamame"
    ]):
        return 120

    # ----------------------------
    # DEFAULT (mixed dish, unknown portion)
    # ----------------------------
    return 200


def burn_suggestions(cal):
    return {
        "Walking": f"{cal/4.5:.0f} min",    # ~4.5 kcal/min (brisk walk)
        "Running": f"{cal/10:.0f} min",    # ~10 kcal/min (moderate run)
        "Cycling": f"{cal/7:.0f} min",     # ~7 kcal/min (moderate bike)
        "Yoga": f"{cal/3:.0f} min",        # ~3 kcal/min (yoga)
        "Gym": f"{cal/6:.0f} min"          # ~6 kcal/min (moderate gym)
    }


def predict_food_top3(image):
    image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(image) / 255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img, verbose=0)[0]
    top3_idx = preds.argsort()[-3:][::-1]
    return [(class_names[i], preds[i]) for i in top3_idx]

def calculate_bmi(weight, height_cm):
    return round(weight / ((height_cm/100)**2), 2)

def bmi_status_and_food(bmi):
    if bmi < 18.5:
        return (
            "Underweight",
            "Energy- and nutrient-rich foods such as cereals, rice, milk or alternatives, fruits, vegetables, nuts or seeds, and adequate protein"
        )
    elif bmi < 25:
        return (
            "Normal",
            "Balanced diet including fruits, vegetables, whole grains, pulses, adequate protein, and healthy fats"
        )
    elif bmi < 30:
        return (
            "Overweight",
            "Balanced meals with fruits, vegetables, whole grains, lean protein, and limited sugar, salt, and fat"
        )
    else:
        return (
            "Obese",
            "Calorie-controlled balanced diet rich in vegetables, fruits, whole grains, and lean protein; limit fried and highly processed foods"
        )


def filter_allergy(meal, allergies):
    if "None" in allergies:
        return meal
    for a in allergies:
        if a.lower() in meal.lower():
            return "Allergy-safe alternative"
    return meal


def health_summary(bmi, status):
    if status == "Underweight":
        return (
            "BMI suggests body weight is below the healthy range. "
            "WHO considers BMI a screening tool. A balanced, nutrient-rich diet and appropriate physical activity are generally recommended. "
            "Medical advice may be helpful if low weight is unintentional."
        )
    elif status == "Normal":
        return (
            "BMI falls within the healthy range. "
            "WHO recommends maintaining a balanced diet and regular physical activity for overall health."
        )
    elif status == "Overweight":
        return (
            "BMI indicates increased body weight. "
            "WHO recommends healthy eating patterns and regular physical activity. "
            "BMI alone does not diagnose health conditions."
        )
    else:  # Obese
        return (
            "BMI indicates obesity, which may be associated with increased health risks. "
            "WHO recommends lifestyle measures such as a balanced diet and regular physical activity. "
            "Professional medical advice may be beneficial."
        )


def exercise_recommendation(status):
    exercises = {
        "Underweight": (
            "Light to moderate physical activity such as walking, yoga, stretching, and light strength exercises, "
            "as recommended by WHO"
        ),
        "Normal": (
            "At least 150–300 minutes of moderate-intensity activity per week "
            "(e.g., brisk walking, cycling, yoga) as per WHO guidelines"
        ),
        "Overweight": (
            "Regular moderate-intensity activities such as brisk walking, cycling, swimming, or yoga, "
            "aiming for at least 150 minutes per week as recommended by WHO"
        ),
        "Obese": (
            "Low-impact activities such as walking, swimming, yoga, or chair exercises, "
            "gradually increasing duration as per WHO guidance"
        )
    }
    return exercises.get(status, "Regular physical activity as recommended by WHO")


# =================================================
# SIDEBAR
# =================================================
st.sidebar.title("🍽️ AI Health Assistant")
option = st.sidebar.radio(
    "Main Options",
    (
        "1️⃣ Enter Food Name Manually",
        "2️⃣ Upload Food Image",
        "3️⃣ BMI Calculator & Health Advisor",
        "4️⃣ Personalized Weekly Diet Planner"
    )
)

# =================================================
# MAIN CONTENT
# =================================================
st.title("🍽️ AI-Based Food Recognition, BMI & Diet Planning System")

# -------------------------------
# OPTION 1
# -------------------------------
if option.startswith("1"):
    with st.form("food_form"):
        food = st.text_input("Enter food name")
        submit_food = st.form_submit_button("Analyze Food")
    if submit_food:
        cal = get_calories(food)
        st.success(f"Calories: {cal} kcal")
        st.subheader("🔥 How to burn these calories")
        for k, v in burn_suggestions(cal).items():
            st.write(f"{k}: {v}")



# -------------------------------
# OPTION 2
# -------------------------------
if option.startswith("2"):
    img = st.file_uploader("Upload food image", ["jpg", "png", "jpeg","csv"])
    if img:
        image = Image.open(img)
        st.image(image, use_column_width=True)
        if st.button("Predict"):
            top3 = predict_food_top3(image)
            st.subheader("Top 3 Predictions")
            for food_name, prob in top3:
                st.write(f"{food_name} — {prob*100:.2f}%")
            main_food = top3[0][0]
            cal = get_calories(main_food)
            st.success(f"Food: {main_food}")
            st.info(f"Calories: {cal} kcal")
            st.markdown(
                "<h3>🔥 How to burn these calories</h3>",
                unsafe_allow_html=True
            )

            #st.subheader("🔥 How to burn these calories")
            for k, v in burn_suggestions(cal).items():
                st.write(f"{k}: {v}")

# -------------------------------
# OPTION 3
# -------------------------------
if option.startswith("3"):
    with st.form("bmi_form"):
        col1, col2 = st.columns(2)
        with col1:
            height = st.number_input("Height (cm)", min_value=50.0, max_value=250.0, step=0.1)
        with col2:
            weight = st.number_input("Weight (kg)", min_value=20.0, max_value=300.0, step=0.1)
        submit_bmi = st.form_submit_button("Calculate BMI")

    if submit_bmi:
        bmi = calculate_bmi(weight, height)
        status, foods = bmi_status_and_food(bmi)
        status_colors = {"Underweight":"blue","Normal":"green","Overweight":"orange","Obese":"red"}
        st.markdown(f"<h3 style='color:{status_colors[status]}'>Health Status: {status}</h3>", unsafe_allow_html=True)
        st.subheader("🍎 Recommended Foods")
        st.write(foods)
        st.subheader("🏋️ Recommended Exercises")
        st.write(exercise_recommendation(status))
        st.subheader("🩺 Smart Health Summary")
        st.write(health_summary(bmi, status))

# -------------------------------
# OPTION 4
# -------------------------------

def age_gender_modifier(age, gender):
    age = int(age)

    if gender == "Male":
        if age < 18:
            return "Adequate energy and nutrient-rich balanced diet to support growth and development (adolescent)"
        elif age < 25:
            return "Balanced diet with adequate energy and nutrients to support an active lifestyle (young adult)"
        elif age < 35:
            return "Balanced diet with appropriate portion sizes and variety of foods (adult)"
        else:
            return "Balanced diet with attention to portion control and heart-healthy food choices (adult)"


    else:  # Female
        if age < 18:
            return "Balanced, nutrient-rich diet to support growth, including iron-rich foods (adolescent)"
        elif age < 25:
            return "Balanced diet with adequate nutrients, including calcium and iron, for overall health (young adult)"
        elif age < 35:
            return "Balanced diet with appropriate portion sizes and adequate fiber intake (adult)"
        else:
            return "Balanced diet with attention to portion control and nutrient density for healthy ageing (adult)"


if option.startswith("4"):
    with st.form("diet_form"):
        name = st.text_input("Name")
        age = st.text_input("Age")
        gender = st.selectbox("Gender", ["Male", "Female"])
        height = st.text_input("Height (cm)")
        weight = st.text_input("Weight (kg)")
        diet = st.selectbox("Diet Preference", ["Veg", "Non-Veg", "Veg + Non-Veg"])
        disease = st.selectbox("Any Disease", ["None", "Diabetes", "BP", "Thyroid"])
        allergies = st.multiselect(
            "Allergies (Mandatory)",
            ["None", "Milk", "Egg", "Nuts", "Seafood", "Gluten"],
            default=["None"]
        )
        submit_diet = st.form_submit_button("Generate Weekly Diet Plan")

    if submit_diet:
        try:
            bmi = calculate_bmi(float(weight), float(height))
            st.success(f"BMI: {bmi}")

            st.subheader(
                f"👋 Hi {name} ({gender}, {age} yrs), here’s your personalized weekly diet plan"
            )

            portion_note = age_gender_modifier(age, gender)
            st.info(f"🧍 Personalization based on Age & Gender: {portion_note}")

            if disease != "None":
                st.warning(f"🩺 Diet customized for {disease} condition")


            def get_allergy_replacement(allergy, diet):
                if diet == "Veg":
                    return {
                        "Milk": "Soy Milk / Almond Milk",
                        "Egg": "Tofu / Chickpea Flour",
                        "Nuts": "Roasted Seeds (Pumpkin, Sunflower)",
                        "Seafood": "Legumes (Lentils, Beans)",
                        "Gluten": "Rice / Millets"
                    }.get(allergy, "Vegetable-based Balanced Dish")

                if diet == "Non-Veg":
                    return {
                        "Milk": "Soy Milk / Almond Milk",
                        "Egg": "Lean Meat or Legumes",
                        "Nuts": "Roasted Seeds (Pumpkin, Sunflower)",
                        "Seafood": "Lean Meat (Chicken) or Legumes",
                        "Gluten": "Rice / Millets"
                    }.get(allergy, "Balanced Protein Dish")

                return {
                    "Milk": "Soy Milk / Almond Milk",
                    "Egg": "Legumes or Lean Meat",
                    "Nuts": "Roasted Seeds",
                    "Seafood": "Legumes or Lean Meat",
                    "Gluten": "Rice / Millets"
                }.get(allergy, "Healthy Balanced Dish")


            def disease_filter(food, disease):
                f = food.lower()

                if disease == "Diabetes":
                    if any(x in f for x in ["sweet", "dessert", "cake", "fried", "soda"]):
                        return "Low-glycemic Vegetable Salad with Protein"
                    if any(x in f for x in ["white rice", "biryani", "paratha"]):
                        return "Controlled portion of Brown Rice with Vegetables"

                if disease == "BP":
                    if any(x in f for x in ["pickle", "fried", "processed", "chips", "salt"]):
                        return "Low-salt Steamed Vegetables with Whole Grains"

                if disease == "Thyroid":
                    if any(x in f for x in ["raw cabbage", "raw cauliflower"]):
                        return "Cooked Mixed Vegetables"

                return food


            def filter_allergy(meal, allergies):
                if "None" in allergies:
                    return meal

                meal_lower = meal.lower()

                for a in allergies:
                    if a == "Seafood" and any(x in meal_lower for x in ["fish", "prawn", "seafood"]):
                        return get_allergy_replacement("Seafood", diet)

                    if a.lower() in meal_lower:
                        return get_allergy_replacement(a, diet)

                return meal
            veg_diet = {
                    "Day": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
                    "Breakfast": ["Oats", "Poha", "Upma", "Idli", "Smoothie", "Paratha", "Dosa"],
                    "Lunch": ["Rice + Dal", "Khichdi", "Veg Rice", "Lemon Rice", "Rajma", "Veg Biryani", "Meals"],
                    "Dinner": ["Roti + Veg", "Soup", "Salad", "Veg Curry", "Soup", "Curd", "Light Salad"]
                }

            nonveg_diet = {
                    "Day": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
                    "Breakfast": ["Egg Omelette", "Boiled Eggs", "Chicken Sandwich", "Egg Bhurji", "Smoothie",
                                  "Egg Toast", "Omelette"],
                    "Lunch": ["Chicken Curry + Rice", "Fish Curry", "Egg Fried Rice", "Grilled Chicken",
                              "Chicken Biryani", "Fish Fry", "Meals"],
                    "Dinner": ["Chicken Soup", "Egg Curry", "Grilled Fish", "Chicken Salad", "Soup", "Fish Curry",
                               "Light Chicken Salad"]
                }

            mixed_diet = {
                    "Day": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
                    "Breakfast": ["Oats", "Egg Omelette", "Upma", "Boiled Eggs", "Smoothie", "Egg Toast", "Dosa"],
                    "Lunch": ["Rice + Dal", "Chicken Curry + Rice", "Veg Rice", "Fish Curry", "Rajma",
                              "Chicken Biryani", "Meals"],
                    "Dinner": ["Roti + Veg", "Chicken Soup", "Salad", "Egg Curry", "Veg Curry", "Fish Curry",
                               "Light Salad"]
                }

            if diet == "Veg":
                    df = pd.DataFrame(veg_diet)
            elif diet == "Non-Veg":
                    df = pd.DataFrame(nonveg_diet)
            else:
                    df = pd.DataFrame(mixed_diet)

            for col in ["Breakfast", "Lunch", "Dinner"]:
                    df[col] = df[col].apply(lambda x: filter_allergy(x, allergies))
                    df[col] = df[col].apply(lambda x: disease_filter(x, disease))

            st.subheader("📅 Weekly Diet Plan")
            st.table(df)

        except ValueError:
                st.error("Height and Weight must be numeric values")

        except Exception as e:
                st.error(f"Unexpected error: {e}")

