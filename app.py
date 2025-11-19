import pickle
import Orange
import streamlit as st

MODEL_PATH = "/Users/abhraghoshcmc/Documents/kNN.pkcls"

@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        knn_model = pickle.load(f)
    domain = knn_model.domain
    attrs = list(domain.attributes)
    name_to_index = {a.name: i for i, a in enumerate(attrs)}
    return knn_model, domain, attrs, name_to_index

knn_model, domain, attrs, name_to_index = load_model()

def set_onehot(values, prefix, value):
    target = prefix + value
    for name, idx in name_to_index.items():
        if name.startswith(prefix):
            values[idx] = 1.0 if name == target else 0.0

def predict_diagnosis(
    Age_decimal,
    Gender,
    Religion,
    Present_District,
    HbA0,
    HbA2,
    HbF,
    S_Window,
    Unknown,
    RBC,
    HB,
    MCV,
    MCH,
    MCHC,
    RDWcv,
):
    values = [0.0] * len(attrs)
    values[name_to_index["Age_decimal"]] = Age_decimal
    set_onehot(values, "Gender=", Gender)
    set_onehot(values, "Religion=", Religion)
    set_onehot(values, "Present District=", Present_District)
    values[name_to_index["HbA0"]] = HbA0
    values[name_to_index["HbA2"]] = HbA2
    values[name_to_index["HbF"]] = HbF
    values[name_to_index["S-Window"]] = S_Window
    values[name_to_index["Unknown"]] = Unknown
    values[name_to_index["RBC"]] = RBC
    values[name_to_index["HB"]] = HB
    values[name_to_index["MCV"]] = MCV
    values[name_to_index["MCH"]] = MCH
    values[name_to_index["MCHC"]] = MCHC
    values[name_to_index["RDWcv"]] = RDWcv
    row = values + [None]
    inst = Orange.data.Instance(domain, row)
    pred = knn_model(inst)
    idx = int(pred)
    label = domain.class_var.values[idx]
    return label

st.title("Hemoglobinopathy KNN Classifier")

gender_options = ["Female", "Male"]
religion_options = [
    "Christianity",
    "Hinduism",
    "Islam",
    "Jainism",
    "Other",
    "Sari Dharma",
]
district_options = [
    "Alipurduar",
    "Bankura",
    "Bardhaman (East)",
    "Bardhaman (West)",
    "Birbhum",
    "Cooch Behar",
    "Dakshin Dinajpur",
    "Darjeeling",
    "East Singhbhum",
    "Hooghly",
    "Howrah",
    "Jalpaiguri",
    "Jammu",
    "Jhargram",
    "Kalimpong",
    "Kamrup",
    "Kolkata",
    "Lakhisarai",
    "Malda",
    "Midnapore (East)",
    "Midnapore(West)",
    "Murshidabad",
    "Nadia",
    "North 24-Parganas",
    "Paschim Bardhaman",
    "Paschim Medinipur",
    "Purba Bardhaman",
    "Purba Medinipur",
    "Purulia",
    "Rampurhat HD",
    "Samba",
    "South 24-Parganas",
    "Uttar Dinajpur",
    "Varanasi",
]

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age (years, decimal)", min_value=0.0, max_value=70.0, value=20.0)
    gender = st.selectbox("Gender", gender_options)
    religion = st.selectbox("Religion", religion_options)
    district = st.selectbox("Present District", district_options)
    hba0 = st.number_input("HbA0 (%)", min_value=0.0, max_value=100.0, value=80.0)
    hba2 = st.number_input("HbA2 (%)", min_value=0.0, max_value=100.0, value=3.0)
    hbf = st.number_input("HbF (%)", min_value=0.0, max_value=100.0, value=1.0)

with col2:
    s_window = st.number_input("S-Window (%)", min_value=0.0, max_value=100.0, value=0.0)
    unknown = st.number_input("Unknown (%)", min_value=0.0, max_value=100.0, value=0.0)
    rbc = st.number_input("RBC (millions/µL)", min_value=0.0, max_value=10.0, value=4.5)
    hb = st.number_input("Hb (g/dL)", min_value=0.0, max_value=25.0, value=11.0)
    mcv = st.number_input("MCV (fL)", min_value=0.0, max_value=120.0, value=80.0)
    mch = st.number_input("MCH (pg)", min_value=0.0, max_value=60.0, value=25.0)
    mchc = st.number_input("MCHC (g/dL)", min_value=0.0, max_value=80.0, value=32.0)
    rdwcv = st.number_input("RDWcv (%)", min_value=0.0, max_value=50.0, value=15.0)

if st.button("Predict diagnosis"):
    diagnosis = predict_diagnosis(
        age,
        gender,
        religion,
        district,
        hba0,
        hba2,
        hbf,
        s_window,
        unknown,
        rbc,
        hb,
        mcv,
        mch,
        mchc,
        rdwcv,
    )
    st.success(f"Predicted diagnosis: {diagnosis}")
