import streamlit as st
import joblib
import numpy as np
import pandas as pd

# --- Configuration & Data ---
CROPS = ["tomato", "potato", "onion", "cucumber", "chili", "ginger", "garlic", "spinach", "coriander"]
CATEGORIES = ["organic", "inorganic"]
LOCATIONS = ["chennai", "thiruvallur", "kanchipuram", "vellore", "madurai", "trichy", "coimbatore", "salem", "thanjavur"]
FEATURE_NAMES = ['crop_match_count', 'price_diff', 'category_match', 'capacity_sufficient', 'trust_vs_quality']
# Add this line at the top of your script near the other configurations
# --- Data & Model Loading (Caching for performance) ---

@st.cache_resource
def load_model():
    try:
        model = joblib.load('rf_match_model.pkl')
        return model
    except Exception as e:
        st.error(f"ERROR loading model: {e}")
        return None

@st.cache_data
def load_data(file_name):
    """Loads either the vendors or farmers dataset."""
    try:
        df = pd.read_csv(file_name)
        return df
    except FileNotFoundError:
        st.error(f"ERROR: {file_name} not found. Please ensure it is in the same directory.")
        return pd.DataFrame() 
    except Exception as e:
        st.error(f"ERROR loading data from {file_name}: {e}")
        return pd.DataFrame()

rf_model = load_model()
vendors_df = load_data("vendors.csv")
farmers_df = load_data("farmers.csv")

# --- CORE FEATURE CALCULATION FUNCTION ---
# --- CORE FEATURE CALCULATION FUNCTION ---
def compute_features(farmer_data, vendor_data, is_farmer_input=True):
    """
    Calculates the 5 features required by the RF model.
    Handles 'crop' fields which may be a list (from Streamlit) or a string (from CSV).
    """
    
    # Helper to ensure crop data is always a set of strings
    def get_crop_set(data, key):
        crops_value = data.get(key)
        if isinstance(crops_value, str):
            # If it's a string (from a CSV row), split it
            return set(crops_value.split(','))
        elif isinstance(crops_value, list):
            # If it's a list (from Streamlit multiselect), convert to set
            return set(crops_value)
        return set() # Default for safety

    # 1. crop_match_count
    farmer_crops = get_crop_set(farmer_data, 'crop_available')
    vendor_crops = get_crop_set(vendor_data, 'crop_needed')
    crop_match_count = len(farmer_crops & vendor_crops)

    # 2. price_diff: Vendor Max Price - Farmer Price
    price_diff = vendor_data['max_price_per_kg'] - farmer_data['price_per_kg']

    # 3. category_match
    category_match = int(farmer_data['category_available'] == vendor_data['category_needed'])

    # 4. capacity_sufficient: Farmer Kgs >= Vendor Kgs
    capacity_sufficient = int(farmer_data['kgs_available'] >= vendor_data['kgs_needed'])

    # 5. trust_vs_quality: Farmer Trust Score - Vendor Quality Preference
    trust_vs_quality = farmer_data['trust_score'] - vendor_data['quality_preference']

    # Return the 5 features in the EXACT order the model expects
    return [
        crop_match_count, 
        price_diff, 
        category_match, 
        capacity_sufficient, 
        trust_vs_quality
    ]


# --- DASHBOARD FUNCTIONS ---

def farmer_dashboard():
    st.title('Farmer Dashboard')
    st.markdown('### Enter your available stock to find matching vendor requirements.')
    
    if vendors_df.empty:
        st.error("Cannot run dashboard: Vendor data failed to load.")
        return

    # Farmer Input Form (identical to previous version)
    with st.form(key='farmer_input_form'):
        col_a, col_b = st.columns(2)
        with col_a:
            farmer_crops_input = st.multiselect('Crop(s) Available', options=CROPS, default=['tomato'])
            farmer_location = st.selectbox('Your Location', options=LOCATIONS, index=LOCATIONS.index('chennai'))
            farmer_category = st.selectbox('Category Available', options=CATEGORIES, index=CATEGORIES.index('organic'))
        with col_b:
            farmer_price = st.number_input('Price per Kg (₹)', min_value=1.0, value=25.0)
            farmer_kgs = st.number_input('KGs Available', min_value=10, value=1000)
            farmer_trust = st.slider('Your Trust Score (1-5)', min_value=1, max_value=5, value=4)
        
        match_button = st.form_submit_button('Find Best Vendors')

    if match_button:
        # 1. Package farmer raw inputs
        farmer_raw = {
            'crop_available': farmer_crops_input,
            'price_per_kg': farmer_price,
            'kgs_available': farmer_kgs,
            'category_available': farmer_category,
            'trust_score': farmer_trust
        }
        
        results = []
        all_features = []
        
        # 2. Compare farmer input against EVERY vendor row
        for _, vendor_row in vendors_df.iterrows():
            features_list = compute_features(farmer_raw, vendor_row, is_farmer_input=True)
            all_features.append(features_list)
            results.append({
                'vendor_id': vendor_row['vendor_id'],
                'vendor_location': vendor_row['vendor_location'],
                'crop_needed': vendor_row['crop_needed'],
                'kgs_needed': vendor_row['kgs_needed'],
                'price_diff': features_list[1],
                'category_match': '✅' if features_list[2] == 1 else '❌',
                'capacity_sufficient': '✅' if features_list[3] == 1 else '❌',
            })
        
        X_predict_df = pd.DataFrame(all_features, columns=FEATURE_NAMES)
        predictions = rf_model.predict(X_predict_df)
        probabilities = rf_model.predict_proba(X_predict_df)[:, 1]

        # 3. Process and display results
        results_df = pd.DataFrame(results)
        results_df['match_label'] = predictions
        results_df['match_probability'] = probabilities
        
        matched_vendors = results_df[results_df['match_label'] == 1].copy()

        st.subheader('Match Results')
        if matched_vendors.empty:
            st.info("No perfect matches found. Showing top 10 potential vendors.")
            display_df = results_df.sort_values(by='match_probability', ascending=False).head(10)
        else:
            st.success(f"Found {len(matched_vendors)} potential match(es)!")
            display_df = matched_vendors.sort_values(by='match_probability', ascending=False)
            
        display_results(display_df)


def vendor_dashboard():
    st.title ("Vendor Dashboard")
    st.markdown('### Enter your requirements to find matching farmers with available stock.')
    
    if farmers_df.empty:
        st.error("Cannot run dashboard: Farmer data failed to load.")
        return

    # Vendor Input Form (collects the opposite data)
    with st.form(key='vendor_input_form'):
        col_c, col_d = st.columns(2)
        with col_c:
            vendor_crops_input = st.multiselect('Crop(s) Needed', options=CROPS, default=['tomato', 'potato'])
            vendor_location = st.selectbox('Your Location', options=LOCATIONS, index=LOCATIONS.index('chennai'))
            vendor_category = st.selectbox('Category Needed', options=CATEGORIES, index=CATEGORIES.index('inorganic'))
        with col_d:
            vendor_max_price = st.number_input('Max Price per Kg (₹)', min_value=1.0, value=30.0)
            vendor_kgs = st.number_input('KGs Needed', min_value=10, value=500)
            vendor_quality = st.slider('Your Quality Preference (1-5)', min_value=1, max_value=5, value=4)
        
        match_button = st.form_submit_button('Find Best Farmers')

    if match_button:
        # 1. Package vendor raw inputs (This is the 'new input' side of the pair)
        vendor_raw = {
            'crop_needed': vendor_crops_input,
            'max_price_per_kg': vendor_max_price,
            'kgs_needed': vendor_kgs,
            'category_needed': vendor_category,
            'quality_preference': vendor_quality
        }
        
        results = []
        all_features = []
        
        # 2. Compare vendor input against EVERY farmer row
        for _, farmer_row in farmers_df.iterrows():
            # Crucial change: pass the farmer_row first, then vendor_raw, but
            # indicate that the farmer_row comes from the CSV (is_farmer_input=False for this purpose)
            features_list = compute_features(farmer_row, vendor_raw, is_farmer_input=False)
            all_features.append(features_list)
            results.append({
                'farmer_id': farmer_row['farmer_id'],
                'farmer_location': farmer_row['farmer_location'],
                'crop_available': farmer_row['crop_available'],
                'kgs_available': farmer_row['kgs_available'],
                'price_per_kg': farmer_row['price_per_kg'], # Display the farmer's price
                'price_diff': features_list[1],
                'category_match': '✅' if features_list[2] == 1 else '❌',
                'capacity_sufficient': '✅' if features_list[3] == 1 else '❌',
            })
        
        X_predict = np.array(all_features)
        predictions = rf_model.predict(X_predict)
        probabilities = rf_model.predict_proba(X_predict)[:, 1]

        # 3. Process and display results
        results_df = pd.DataFrame(results)
        results_df['match_label'] = predictions
        results_df['match_probability'] = probabilities
        
        matched_farmers = results_df[results_df['match_label'] == 1].copy()

        st.subheader('Match Results')
        if matched_farmers.empty:
            st.info("No perfect matches found. Showing top 10 potential farmers.")
            display_df = results_df.sort_values(by='match_probability', ascending=False).head(10)
        else:
            st.success(f"Found {len(matched_farmers)} potential match(es)!")
            display_df = matched_farmers.sort_values(by='match_probability', ascending=False)
            
        display_results(display_df, is_vendor_search=True)


def display_results(df, is_vendor_search=False):
    """Reusable function to display the results table."""
    
    if is_vendor_search:
        # Vendor searching for Farmers
        columns_to_show = ['farmer_id', 'farmer_location', 'crop_available', 'kgs_available', 'price_per_kg', 'price_diff', 'category_match', 'capacity_sufficient', 'match_probability']
        rename_map = {'match_probability': 'Prob. (%)', 'price_diff': 'Margin (₹)', 'price_per_kg': 'Farmer Price (₹)'}
    else:
        # Farmer searching for Vendors
        columns_to_show = ['vendor_id', 'vendor_location', 'crop_needed', 'kgs_needed', 'price_diff', 'category_match', 'capacity_sufficient', 'match_probability']
        rename_map = {'match_probability': 'Prob. (%)', 'price_diff': 'Margin (₹)'}

    st.dataframe(
        df[columns_to_show].rename(columns=rename_map),
        column_config={
            "Prob. (%)": st.column_config.ProgressColumn(
                "Prob. (%)", format="%0.2f", min_value=0.0, max_value=1.0
            )
        },
        hide_index=True
    )


# --- MAIN APP ENTRY POINT ---

if rf_model is None or vendors_df.empty or farmers_df.empty:
    st.error("Application cannot run due to missing model or data files.")
else:
    # Use Streamlit's session state to manage the current page/role
    if 'role' not in st.session_state:
        st.session_state.role = None

    st.sidebar.title("Choose Your Role")

    # Sidebar buttons to select role
    if st.sidebar.button("I am a Farmer"):
        st.session_state.role = 'farmer'
    if st.sidebar.button("I am a Vendor"):
        st.session_state.role = 'vendor'
    if st.sidebar.button("Home Page"):
        st.session_state.role = None
        
    st.sidebar.markdown("---")
    
    # Render the appropriate dashboard based on the selected role
    if st.session_state.role == 'farmer':
        farmer_dashboard()
    elif st.session_state.role == 'vendor':
        vendor_dashboard()
    else:
        st.markdown("<h1 style='text-align: center; justify-content: center; font-size: 80px'>Mandi Connect</h1>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; font-size:30px;'>Bridging the gap between farmers and vendors</p>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: grey; font-size:20px;'>Choose your role from the sidebar</p>", unsafe_allow_html=True)
