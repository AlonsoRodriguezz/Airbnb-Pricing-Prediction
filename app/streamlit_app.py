import streamlit as st
import requests
# Page configuration
st.set_page_config(
    page_title="StayPrice",
    page_icon="🏡",
    layout="centered"
)

# Page title
st.title("🏡 StayPrice")
st.subheader("Airbnb Price Prediction")
st.write(
    "Estimate the total price (2-night stay for 2 guests, EUR) of an "
    "Airbnb listing across 10 European cities."
)

# Available cities
cities = [
    "Amsterdam",
    "Athens",
    "Barcelona",
    "Berlin",
    "Budapest",
    "Lisbon",
    "London",
    "Paris",
    "Rome",
    "Vienna"
]

# Main inputs
st.header("Property Details")

city = st.selectbox("City", cities)

room_type = st.selectbox(
    "Room type",
    ["Entire home/apt", "Private room", "Shared room"]
)

person_capacity = st.selectbox(
    "Guest capacity",
    [2, 3, 4, 5, 6]
)

bedrooms = st.number_input(
    "Bedrooms",
    min_value=0,
    max_value=10,
    value=2
)

# Advanced inputs
with st.expander("Advanced Options"):

    st.subheader("Host Information")

    host_is_superhost = st.checkbox("Is the host a Superhost?")

    multi = st.selectbox(
        "Multiple listings?",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    biz = st.selectbox(
        "Business listing?",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    st.subheader("Listing Quality")

    cleanliness_rating = st.slider(
        "Cleanliness rating",
        0.0, 10.0, 9.0,
        step=0.5
    )

    guest_satisfaction_overall = st.slider(
        "Guest satisfaction",
        0.0, 100.0, 95.0,
        step=5.0
    )

    st.subheader("Location Quality")

    dist = st.slider(
        "Distance from city centre (km)",
        min_value=0.0,
        max_value=30.0,
        value=5.0,
        step=1.0
    )

    metro_dist = st.number_input(
        "Distance from metro (km)",
        min_value=0.0,
        value=0.3
    )

    attr_index_norm = st.slider(
        "Attraction index",
        min_value=0.0,
        max_value=100.0,
        value=80.0,
        step=1.0
    )

    rest_index_norm = st.slider(
        "Restaurant index",
        min_value=0.0,
        max_value=100.0,
        value=75.0,
        step=1.0
    )

    st.subheader("Booking Conditions")

    is_weekend = st.selectbox(
        "Weekend booking?",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

# Generate prediction
if st.button("Generate Price Prediction", type="primary"):

    listing = {
        "city": city.lower(),
        "room_type": room_type,
        "person_capacity": person_capacity,
        "host_is_superhost": host_is_superhost,
        "multi": multi,
        "biz": biz,
        "cleanliness_rating": cleanliness_rating,
        "guest_satisfaction_overall": guest_satisfaction_overall,
        "bedrooms": bedrooms,
        "dist": dist,
        "metro_dist": metro_dist,
        "attr_index_norm": attr_index_norm,
        "rest_index_norm": rest_index_norm,
        "is_weekend": is_weekend
    }

    response = requests.post(
        "http://127.0.0.1:8000/predict",
        json=listing
    )

    prediction = response.json()["predicted_price"]

    st.metric("Estimated Price (2 nights, 2 guests)", f"€{prediction:.2f}")

    st.subheader("Listing Data Sent to API")
    st.json(listing)  
