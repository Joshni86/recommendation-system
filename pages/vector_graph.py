import streamlit as st
import backend as rag
import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA
import numpy as np
import warnings

st.title("Vector Visualization")
st.subheader("View your embeddings in a nice plot that uses PCA")
st.divider()

query = st.text_input("Enter a query to visualize it")

if st.button("Plot"):
    with st.spinner("Calculating from 768 dimensions to 2"):
        # Get data from backend
        data = rag.get_vectors_for_visualisation(query)

        #2. Prepare Data for PCA
        # We need a list of all vectors (Query + Docs)
        all_vectors = [data["query_vector"]] + [d["vector"] for d in data["docs"]]
        all_labels = ["YOUR QUERY"] + [d["content"][:50] + "..." for d in data["docs"]]
        all_types = ["Query"] + ["Result" for _ in data["docs"]]
        
        # 3. Reduce Dimensions (768 -> 2)
        vector_matrix = np.array(all_vectors, dtype=float)
        n_points = len(all_vectors)
        n_components = min(2, n_points)

        # Handle degenerate cases where PCA can produce runtime warnings
        # (e.g., all vectors are identical -> zero total variance)
        has_valid_shape = n_points >= 2 and vector_matrix.ndim == 2
        has_finite_values = np.isfinite(vector_matrix).all()
        has_variance = np.var(vector_matrix, axis=0).sum() > 0 if has_valid_shape else False

        if has_valid_shape and has_finite_values and has_variance:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                pca = PCA(n_components=n_components)
                reduced_vectors = pca.fit_transform(vector_matrix)

            # Safety fallback in case PCA still returns non-finite values
            if not np.isfinite(reduced_vectors).all():
                reduced_vectors = np.zeros((n_points, 2), dtype=float)
                st.info("Vectors were too similar for PCA. Showing an overlap plot instead.")
        else:
            reduced_vectors = np.zeros((n_points, 2), dtype=float)
            st.info("Not enough variation to run PCA. Showing an overlap plot instead.")
        
        # 4. Create DataFrame for Plotly
        df = pd.DataFrame(reduced_vectors, columns=["x", "y"])
            
        df["label"] = all_labels
        df["type"] = all_types
        df["full_text"] = ["User Query"] + [d["content"] for d in data["docs"]]

        # 5. Plot Interactive Chart
        fig = px.scatter(
            df, 
            x="x", 
            y="y", 
            color="type",
            text="label",
            hover_data=["full_text"],
            title="Semantic Distance Map",
            size_max=20,
            color_discrete_map={"Query": "red", "Result": "blue"}
        )
        
        # Make it look nice
        fig.update_traces(textposition='top center', marker=dict(size=15))
        fig.update_layout(height=600)
        
        st.plotly_chart(fig, use_container_width=True)
        st.success("Plot generated!")