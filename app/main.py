
import streamlit as st

from services.predictor import predict_tweet


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MISINT | Misinformation Intelligence",
    page_icon="🔍",
    layout="wide"
)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("MISINT")
st.subheader("Misinformation Intelligence Platform")

st.markdown(
    """
    Analyse social-media content using machine learning
    and explore misinformation propagation patterns.
    """
)

st.divider()


# --------------------------------------------------
# TWEET ANALYZER
# --------------------------------------------------

st.header("Tweet Analyzer")

st.write(
    "Enter a tweet to predict its PHEME veracity category."
)

tweet = st.text_area(
    "Enter tweet text",
    placeholder="Paste your tweet here...",
    height=150
)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button("Analyse Tweet", type="primary"):

    if not tweet.strip():

        st.warning("Please enter a tweet first.")

    else:

        try:

            with st.spinner("Analysing tweet..."):

                result = predict_tweet(tweet)

            prediction = result["prediction"]
            scores = result["decision_scores"]

            st.divider()

            st.subheader("Analysis Result")

            st.success(
                f"Predicted Category: {prediction.replace('-', ' ').title()}"
            )

            st.subheader("SVM Decision Scores")

            st.caption(
                "These are model decision scores, not probabilities."
            )

            st.bar_chart(scores)

            with st.expander("View numerical scores"):

                st.json(scores)

            st.info(
                "This prediction reflects patterns learned from "
                "the PHEME dataset. It is not independent factual "
                "verification of the tweet."
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "MISINT | Research-based Misinformation Intelligence System"
)
