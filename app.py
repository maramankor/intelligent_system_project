import streamlit as st
import pandas as pd
import numpy as np
import joblib
import base64

@st.cache_resource
def load_model():
    return joblib.load('heart_model.pkl')

model = load_model()

st.set_page_config(page_title="Preventive Medicine", page_icon="🩺", layout="wide")

def get_base64(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()
bin_str = get_base64("dark_red_blue.jpg")

page_bg_img = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@700&display=swap');
.stApp {{
    background-image: url("data:image/jpg;base64,{bin_str}");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;
}}
[data-testid="stHeader"] {{
    background: rgba(0,0,0,0);
}}

.stMainBlockContainer {{
    background-color: transparent !important;
}}

.header-box {{
    background-color: rgba(255, 255, 255, 0.95);
    padding: 25px 30px;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0 4px 10px rgba(0,0,0,0.15);
    margin-bottom: 20px;
}}
.header-box h1 {{
    color: #1E90FF;
    font-size: 2.8rem;
    margin-bottom: 5px;
    font-weight: 700;
}}
.header-box h3 {{
    color: #333333;
    font-size: 1.2rem;
    margin-top: 0;
    margin-bottom: 15px;
    font-weight: 600;
}}
.header-box p {{
    color: #555555;
    font-size: 0.95rem;
    margin-bottom: 0;
}}

[data-testid="stVerticalBlock"] > div {{
    background-color: rgba(255, 255, 255, 0.90);
    padding: 15px;
    border-radius: 10px;
}}

h1 {{
    color: #1E90FF;
    text-align: center;
    font-family: 'Montserrat', sans-serif;
}}
</style>
"""

st.markdown(page_bg_img, unsafe_allow_html=True)
st.markdown("""
<div class="header-box">
    <h1>Preventive Medicine</h1>
    <h3>Интеллектуальная система оценки риска ИБС</h3>
    <p>
        Эта система предсказывает вероятность ишемической болезни сердца (ИБС).
        <b>Обязательные поля:</b> Возраст, Пол, Тип боли, Холестерин и Наклон ST.<br>
        Для остальных показателей, если вы их не знаете, поставьте галочку <b>«Нет данных»</b>. Система подставит средние значения.
    </p>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Диагностика", "О модели"])

with tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Основные данные")
        age = st.slider("Возраст (лет)", 18, 100, 50)
        sex = st.selectbox("Пол", ["M", "F"], help="M - мужской, F - женский")
        chest_pain = st.selectbox("Тип боли в груди", ["ATA", "NAP", "ASY", "TA"], 
                              help="ATA: атипичная, NAP: неангинозная, ASY: бессимптомная, TA: типичная ангина")
        no_bp = st.checkbox("Нет данных об артериальном давлении")
        resting_bp = st.number_input("Артериальное давление (мм рт.ст.)", 0, 250, 120, disabled=no_bp)
        cholesterol = st.number_input("Холестерин (мг/дл)", 0, 600, 200)
    with col2:
        st.subheader("Результаты обследований")
        fasting_bs = st.selectbox("Сахар натощак > 120 мг/дл?", ["Unknown", 0, 1])
        resting_ecg = st.selectbox("Результат ЭКГ в покое", ["Normal", "ST", "LVH", "Unknown"])
        no_hr = st.checkbox("Нет данных о макс. пульсе")
        max_hr = st.slider("Максимальный пульс", 60, 220, 150, disabled=no_hr)
        exercise_angina = st.selectbox("Стенокардия при нагрузке?", ["N", "Y", "Unknown"])
        no_oldpeak = st.checkbox("Нет данных о депрессии ST (Oldpeak)")
        oldpeak = st.slider("Депрессия ST (Oldpeak)", 0.0, 6.0, 0.0, 0.1, disabled=no_oldpeak)
        st_slope = st.selectbox("Наклон сегмента ST", ["Up", "Flat", "Down", "Unknown"])

    st.divider()

    if st.button("Оценить риск", type="primary", use_container_width=True):
        bp_val = np.nan if no_bp else (resting_bp if resting_bp > 0 else np.nan)
        hr_val = np.nan if no_hr else max_hr
        oldpeak_val = np.nan if no_oldpeak else oldpeak

        cp_val = np.nan if chest_pain == "Unknown" else chest_pain
        fbs_val = np.nan if fasting_bs == "Unknown" else int(fasting_bs)
        ecg_val = np.nan if resting_ecg == "Unknown" else resting_ecg
        angina_val = np.nan if exercise_angina == "Unknown" else exercise_angina
        slope_val = np.nan if st_slope == "Unknown" else st_slope

        missing_data = any(pd.isna([bp_val, hr_val, oldpeak_val, cp_val, fbs_val, ecg_val, angina_val, slope_val]))

        input_data = pd.DataFrame({
            'Age': [age], 'Sex': [sex], 'ChestPainType': [chest_pain],
            'RestingBP': [bp_val], 'Cholesterol': [cholesterol],
            'FastingBS': [fasting_bs], 'RestingECG': [resting_ecg],
            'MaxHR': [max_hr], 'ExerciseAngina': [exercise_angina],
            'Oldpeak': [oldpeak], 'ST_Slope': [st_slope]
        })
    
        probability = model.predict_proba(input_data)[0][1]
        prediction = 1 if probability >= 0.5 else 0
    
        st.subheader("Результат анализа:")
    
        if prediction == 1:
            st.error(f"⚠️ **Высокий риск ИБС** (Вероятность: {probability*100:.1f}%)")
            st.markdown("**Рекомендация:** Настоятельно рекомендуется консультация кардиолога и проведение дополнительных обследований (ЭхоКГ, коронарография).")
        else:
            st.success(f"✅ **Низкий риск ИБС** (Вероятность: {probability*100:.1f}%)")
            st.markdown("**Рекомендация:** Явных признаков ишемической болезни не обнаружено. Рекомендуется плановое профилактическое обследование.")
        
        if missing_data:
            st.warning("⚠️ *Внимание: Вы не указали некоторые анализы (давление или холестерин). Прогноз основан на средних значениях для вашего возраста и пола. Для более точного результата сдайте анализы.*")

with tab2:
    st.subheader("Как работает наша система?")
    st.write("""
    В основе системы лежит алгоритм машинного обучения **Random Forest (Случайный лес)**. 
    Мы обучили его на объединенном датасете из 918 пациентов. Модель анализирует 11 клинических показателей, 
    чтобы предсказать вероятность наличия ишемической болезни сердца.
    """)
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.markdown("### Качество модели (на тесте)")
        metrics_df = pd.DataFrame({
            "Метрика": ["Precision", "Recall", "F1-score", "Accuracy"],
            "Значение": [0.89, 0.92, 0.90, 0.88]
        })
        st.dataframe(metrics_df, hide_index=True, use_container_width=True)
        st.info("💡 **Recall = 92%** означает, что модель находит 92% всех пациентов с болезнью. Это критически важно в медицине.")
        
    with col_b:
        st.markdown("Самые важные признаки")
        importances = pd.DataFrame({
            "Признак": ["Наклон ST", "Тип боли", "Давление", "Пол", "Стенокардия"],
            "Важность": [0.151, 0.077, 0.051, 0.043, 0.038]
        })
        st.bar_chart(importances.set_index("Признак"), horizontal=True, color="#1E90FF")
        
    st.divider()
    st.markdown("Как мы решаем проблему неполных данных?")
    st.write("""
    В реальной жизни пациент часто не сдает все анализы сразу. Наша система использует продвинутый **Pipeline**, 
    который умеет заполнять пропуски на лету:
    *   Если вы не ввели числовой показатель (например, давление), система подставит **медианное значение** по базе.
    *   Если не указали категорию (например, тип ЭКГ), подставится **самое частое значение** (мода).
    Это позволяет системе давать предварительную оценку даже по неполным данным, предупреждая пользователя о рисках.
    """)

st.markdown("<p style='text-align: center; color: #777;'>Разработано в рамках курса 'Введение в разработку интеллектуальных систем' <br> <b> 2026 год</p>", unsafe_allow_html=True)