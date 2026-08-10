import pickle
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

st.set_page_config(
    page_title="Инференс моделей",
    layout="wide"
)

st.title("Обнаружение мошенничества")

FEATURE_COLS = [
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_purchase_price",
    "repeat_retailer",
    "used_chip",
    "used_pin_number",
    "online_order"
]

def show_model_load_warning(model_name, error):
    st.warning(
        f"Модель «{model_name}» не загружена: {error}. "
        "Чаще всего причина в несовместимости версий numpy, scikit-learn или joblib."
    )


@st.cache_resource
def load_models():
    models = {}
    errors = {}

    model_loaders = {
        "Дерево решений": lambda: joblib.load(MODELS_DIR / "ml1_classic.joblib"),
        "Градиентный бустинг": lambda: joblib.load(MODELS_DIR / "ml2_boost.joblib"),
        "Случайный лес": lambda: joblib.load(MODELS_DIR / "ml4_bagging.joblib"),
    }

    for model_name, loader in model_loaders.items():
        try:
            models[model_name] = loader()
        except Exception as error:
            errors[model_name] = error

    catboost_path = MODELS_DIR / "ml3_catboost.cbm"
    xgboost_path = MODELS_DIR / "ml3_xgboost.json"
    advanced_path = MODELS_DIR / "ml3_adv.joblib"

    try:
        if catboost_path.exists():
            cb = CatBoostClassifier()
            cb.load_model(catboost_path)
            models["CatBoost"] = cb
        elif xgboost_path.exists():
            xgb = XGBClassifier()
            xgb.load_model(xgboost_path)
            models["XGBoost"] = xgb
        elif advanced_path.exists():
            models["Продвинутый бустинг"] = joblib.load(advanced_path)
    except Exception as error:
        errors["Продвинутая модель"] = error

    try:
        with open(MODELS_DIR / "ml5_stacking.pkl", "rb") as file:
            models["Стекинг"] = pickle.load(file)
    except Exception as error:
        errors["Стекинг"] = error

    return models, errors

models_dict, model_errors = load_models()

for failed_model, error in model_errors.items():
    show_model_load_warning(failed_model, error)

if not models_dict:
    st.error(
        "Не удалось загрузить ни одну модель. Установите версии библиотек из requirements.txt "
        "или переобучите и сохраните модели в текущем окружении."
    )
    st.stop()

model_name = st.selectbox("Выберите модель", list(models_dict.keys()))
model = models_dict[model_name]

tab1, tab2 = st.tabs(["Ручной ввод", "Загрузка CSV"])

def prepare_input_data(data):
    df = data.copy()
    available = [c for c in FEATURE_COLS if c in df.columns]
    if len(available) != len(FEATURE_COLS):
        missing = set(FEATURE_COLS) - set(available)
        st.warning(f"Отсутствуют признаки: {missing}. Предсказание может быть некорректным.")
    df = df[available] if available else df
    return df[FEATURE_COLS] if set(FEATURE_COLS).issubset(df.columns) else df

with tab1:
    st.subheader("Введите данные одной транзакции")

    input_data = {}

    for col in FEATURE_COLS:
        if col == "distance_from_home":
            label = "Расстояние от дома до места транзакции (км)"
            val = st.number_input(label, min_value=0.0, value=10.0, step=0.1, key=f"num_{col}")
            input_data[col] = float(val)
        elif col == "distance_from_last_transaction":
            label = "Расстояние от предыдущей транзакции (км)"
            val = st.number_input(label, min_value=0.0, value=5.0, step=0.1, key=f"num_{col}")
            input_data[col] = float(val)
        elif col == "ratio_to_median_purchase_price":
            label = "Отношение суммы покупки к медиане по карте"
            val = st.number_input(label, min_value=0.0, value=1.0, step=0.01, key=f"num_{col}")
            input_data[col] = float(val)
        else:
            label = {
                "repeat_retailer": "Повторный продавец?",
                "used_chip": "Использован чип карты?",
                "used_pin_number": "Введён PIN-код?",
                "online_order": "Онлайн-заказ?"
            }[col]

            val = st.radio(
                label=label,
                options=["Нет", "Да"],
                horizontal=True,
                key=f"radio_{col}",
                index=0
            )
            input_data[col] = 1.0 if val == "Да" else 0.0

    if st.button("Выполнить предсказание", type="primary", use_container_width=True):
        try:
            df_input = pd.DataFrame([input_data])[FEATURE_COLS]
            pred = int(model.predict(df_input)[0])
            pred_prob = float(model.predict_proba(df_input)[0][1]) if hasattr(model, "predict_proba") else None

            if pred == 1:
                st.error(f"МОШЕННИЧЕСКАЯ ТРАНЗАКЦИЯ\nВероятность: {pred_prob:.2%}" if pred_prob else "МОШЕННИЧЕСКАЯ ТРАНЗАКЦИЯ")
            else:
                st.success(f"НОРМАЛЬНАЯ ТРАНЗАКЦИЯ\nВероятность мошенничества: {pred_prob:.2%}" if pred_prob else "НОРМАЛЬНАЯ ТРАНЗАКЦИЯ")
        except Exception as e:
            st.error(f"Ошибка предсказания: {str(e)}")

with tab2:
    st.subheader("Загрузите файл .csv")
    st.info(f"Ожидаемые признаки: {', '.join(FEATURE_COLS)}")

    uploaded = st.file_uploader("Выберите CSV-файл", type=["csv"])

    if uploaded:
        try:
            df_upload = pd.read_csv(uploaded)
            st.write("Первые строки файла:")
            st.dataframe(df_upload.head())

            if st.button("Предсказать по файлу"):
                df_processed = prepare_input_data(df_upload)
                preds = model.predict(df_processed)
                preds_prob = model.predict_proba(df_processed)[:, 1] if hasattr(model, "predict_proba") else None

                result_df = df_upload.copy()
                result_df["prediction"] = preds
                result_df["is_fraud"] = ["Да" if p == 1 else "Нет" for p in preds]

                if preds_prob is not None:
                    result_df["prob_fraud"] = preds_prob.round(4)

                st.write("Результаты:")
                st.dataframe(result_df.head())

                st.download_button(
                    label="Скачать результаты (CSV)",
                    data=result_df.to_csv(index=False).encode('utf-8'),
                    file_name="fraud_predictions.csv",
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Ошибка обработки файла: {str(e)}")
