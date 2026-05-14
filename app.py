import pickle

import pandas as pd
import streamlit as st


model = pickle.load(open("model.pickle", "rb"))

pclass_d = {1: "Pierwsza", 2: "Druga", 3: "Trzecia"}
title_d = {
    "Mr": "Mr",
    "Mrs": "Mrs",
    "Miss": "Miss",
    "Master": "Master",
    "Other": "Inne",
}


def main():
    st.set_page_config(page_title='Czy przeżyłbyś katastrofę "Titanica"?')

    st.image(
        "https://media1.popsugar-assets.com/files/thumbor/7CwCuGAKxTrQ4wPyOBpKjSsd1JI/fit-in/2048xorig/filters:format_auto-!!-:strip_icc-!!-/2017/04/19/743/n/41542884/5429b59c8e78fbc4_MCDTITA_FE014_H_1_.JPG",
        use_container_width=True,
    )

    st.title('Czy przeżyłbyś katastrofę "Titanica"?')
    st.write("Uzupełnij dane pasażera i sprawdź wynik modelu.")

    left, right = st.columns(2)

    with left:
        title = st.selectbox(
            "Tytuł pasażera",
            list(title_d.keys()),
            format_func=lambda x: title_d[x],
        )
        age = st.slider("Wiek", value=30, min_value=1, max_value=100)

    with right:
        pclass = st.radio(
            "Klasa biletu",
            list(pclass_d.keys()),
            format_func=lambda x: pclass_d[x],
        )

    passenger = pd.DataFrame(
        {
            "Pclass": [pclass],
            "Age": [age],
            "Title": [title],
        }
    )

    prediction = model.predict(passenger)[0]
    probability = model.predict_proba(passenger)[0][1]

    st.header("Wynik")

    if prediction == 1:
        st.success("Pasażer prawdopodobnie przeżyłby katastrofę.")
    else:
        st.error("Pasażer prawdopodobnie nie przeżyłby katastrofy.")

    st.write(f"Prawdopodobieństwo przeżycia: **{probability * 100:.2f}%**")
    st.progress(float(probability))


if __name__ == "__main__":
    main()
