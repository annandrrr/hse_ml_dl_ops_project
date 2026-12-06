from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


EXAMPLES_DIR = Path(__file__).parent / "examples"
PRICE_COLUMN = "predicted_price"


def read_predictions(source):
    data = pd.read_csv(source)

    if PRICE_COLUMN not in data.columns:
        raise ValueError(f"В CSV нужен столбец {PRICE_COLUMN}.")

    prices = pd.to_numeric(data[PRICE_COLUMN], errors="coerce")
    if prices.empty:
        raise ValueError("CSV содержит заголовок, но в нём нет строк с прогнозами.")

    invalid = prices.isna() | prices.isin([float("inf"), float("-inf")])
    if invalid.any():
        raise ValueError(f"Строк с пустым или некорректным прогнозом: {invalid.sum()}.")

    return prices


def select_sample(label, example_name):
    st.subheader(label)
    uploaded = st.file_uploader("Загрузите CSV", type=["csv"], key=example_name)
    source = uploaded if uploaded is not None else EXAMPLES_DIR / example_name

    try:
        prices = read_predictions(source)
    except (OSError, ValueError) as error:
        st.error(f"Не удалось прочитать выборку. {error}")
        return None

    filename = uploaded.name if uploaded is not None else example_name
    st.caption(f"Файл: {filename}. Строк: {len(prices)}.")
    st.dataframe(prices.head().to_frame(), hide_index=True)
    return prices


st.set_page_config(page_title="Анализ прогнозов Airbnb", layout="wide")
st.title("Анализ прогнозов цен Airbnb")
st.write("Загрузите CSV со столбцом predicted_price или используйте примеры проекта.")

left, right = st.columns(2)

with left:
    baseline = select_sample("Базовая выборка", "baseline_predictions.csv")

with right:
    new = select_sample("Новая выборка", "new_predictions.csv")

if baseline is None or new is None:
    st.stop()

samples = [("Базовая", baseline), ("Новая", new)]

st.subheader("Сравнение прогнозных цен")

summary = pd.DataFrame([
    {
        "Выборка": label,
        "Число объектов": len(prices),
        "Среднее": prices.mean(),
        "Медиана": prices.median(),
        "Минимум": prices.min(),
        "Максимум": prices.max(),
    }
    for label, prices in samples
])

st.dataframe(summary.round(2), hide_index=True)

median_change = new.median() - baseline.median()
st.metric("Разница медиан (новая минус базовая)", f"{median_change:+.2f}")

chart_data = pd.concat(
    [
        pd.DataFrame({"sample": label, "price": prices})
        for label, prices in samples
    ],
    ignore_index=True,
)

sample_color = alt.Color(
    "sample:N",
    title="Выборка",
    scale=alt.Scale(
        domain=["Базовая", "Новая"],
        range=["#3569A8", "#D27628"],
    ),
)

st.subheader("Распределение прогнозных цен")

histogram = (
    alt.Chart(chart_data)
    .transform_bin(
        as_=["price_from", "price_to"],
        field="price",
        bin=alt.Bin(maxbins=40),
    )
    .transform_aggregate(
        objects="count()",
        groupby=["sample", "price_from", "price_to"],
    )
    .transform_joinaggregate(total="sum(objects)", groupby=["sample"])
    .transform_calculate(share="datum.objects / datum.total")
    .mark_bar(opacity=0.55)
    .encode(
        x=alt.X("price_from:Q", bin="binned", title="Прогнозная цена"),
        x2="price_to:Q",
        y=alt.Y(
            "share:Q",
            title="Доля объектов в выборке",
            axis=alt.Axis(format=".0%"),
            stack=None,
        ),
        color=sample_color,
        tooltip=[
            alt.Tooltip("sample:N", title="Выборка"),
            alt.Tooltip("price_from:Q", title="Цена от"),
            alt.Tooltip("price_to:Q", title="Цена до"),
            alt.Tooltip("objects:Q", title="Число объектов"),
            alt.Tooltip("share:Q", title="Доля объектов", format=".1%"),
        ],
    )
)

st.altair_chart(histogram)

st.subheader("Разброс прогнозных цен")

boxplot = (
    alt.Chart(chart_data)
    .mark_boxplot(size=45, extent=1.5)
    .encode(
        x=alt.X("price:Q", title="Прогнозная цена"),
        y=alt.Y("sample:N", title=None, sort=["Базовая", "Новая"]),
        color=sample_color,
    )
    .properties(height=180)
)

st.altair_chart(boxplot)
st.caption(
    "Линия внутри прямоугольника показывает медиану. "
    "Прямоугольник охватывает средние 50% прогнозов. "
    "Отдельные точки показывают значения за пределами усов."
)