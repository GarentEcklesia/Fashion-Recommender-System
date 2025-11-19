import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Fashion Recommender System",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #FF1493;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .sub-header {
        font-size: 1.5rem;
        color: #FF69B4;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .product-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .recommendation-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        color: white;
    }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 20px;
        padding: 0.5rem 2rem;
        border: none;
        font-weight: bold;
    }
    .narrow-button-container {
        display: flex; /* Use flexbox for centering */
        justify-content: center; /* Center horizontally */
        width: 100%; /* Take full column width for centering */
    }
    .narrow-button-container > div > button {
        width: 40%; /* Set a specific width for the button itself (e.g., 40% of the container) */
        min-width: 250px; 
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load all necessary data"""
    try:
        df = pd.read_csv('cleaned_products.csv')
        embeddings = np.load('product_embeddings.npy')
        cosine_sim = np.load('cosine_similarity_matrix.npy')
        hybrid_sim = np.load('hybrid_similarity_matrix.npy')
        return df, embeddings, cosine_sim, hybrid_sim
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()

def get_recommendations(item_name, df, similarity_matrix, top_n=5, diversity_factor=0.3):
    """Get recommendations with diversity - FIXED VERSION"""
    try:
        if item_name not in df['item_name'].values:
            st.error(f"Item '{item_name}' not found in dataset!")
            return pd.DataFrame()
        
        idx = df[df['item_name'] == item_name].index[0]
        
        position = df.index.get_loc(idx)
        
        sim_scores = list(enumerate(similarity_matrix[position]))
        
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = [x for x in sim_scores if x[0] != position]  
        
        if len(sim_scores) == 0:
            return pd.DataFrame()
        
        recommendations = []
        selected_categories = []
        
        for prod_position, score in sim_scores:
            if len(recommendations) >= top_n:
                break
            
            actual_idx = df.index[prod_position]
            prod_category = df.loc[actual_idx, 'category']
            
            diversity_penalty = selected_categories.count(prod_category) * diversity_factor
            adjusted_score = score - diversity_penalty
            
            recommendations.append((actual_idx, adjusted_score, score))
            selected_categories.append(prod_category)
        
        recommendations = sorted(recommendations, key=lambda x: x[1], reverse=True)
        
        top_indices = [x[0] for x in recommendations[:top_n]]
        top_scores = [x[2] for x in recommendations[:top_n]]
        
        results = df.loc[top_indices].copy()
        results['similarity_score'] = top_scores
        results['rank'] = range(1, len(results) + 1)
        
        return results[['rank', 'item_name', 'category', 
                       'price', 'colour', 'shop_name', 'similarity_score']]
    
    except Exception as e:
        st.error(f"Error generating recommendations: {e}")
        import traceback
        st.error(traceback.format_exc())
        return pd.DataFrame()

def display_product_card(row, is_main=False):
    """Display a product card"""
    if is_main:
        st.markdown(f"""
        <div class="product-card">
            <h2>🛍️ {row['item_name']}</h2>
            <p><strong>Item ID:</strong> {row['item_name']}</p>
            <p><strong>Category:</strong> {row['category']}</p>
            <p><strong>Price:</strong> Rp {row['price']:,.0f}</p>
            <p><strong>Color:</strong> {row['colour']}</p>
            <p><strong>Shop:</strong> {row['shop_name']}</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        similarity_pct = row['similarity_score'] * 100
        st.markdown(f"""
        <div class="recommendation-card">
            <h4>#{row['rank']} - {row['item_name']}</h4>
            <p>📦 <strong>Category:</strong> {row['category']} | 
               💰 <strong>Price:</strong> Rp {row['price']:,.0f} | 
               🎨 <strong>Color:</strong> {row['colour']}</p>
            <p>🏪 <strong>Shop:</strong> {row['shop_name']}</p>
            <p>✨ <strong>Match Score:</strong> {similarity_pct:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)

def main():
    st.markdown('<h1 class="main-header">👗 Fashion Recommender System 🛍️</h1>', 
                unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Discover your perfect style with AI-powered recommendations!</p>', 
                unsafe_allow_html=True)
    
    with st.spinner('Loading fashion data...'):
        df, embeddings, cosine_sim, hybrid_sim = load_data()
    
    df = df.reset_index(drop=True)
    
    st.success(f"✅ Loaded {len(df)} products successfully!")
    
    st.sidebar.title("⚙️ Settings")
    
    st.sidebar.markdown("### 🔍 Filters")
    
    selected_category = st.sidebar.multiselect(
        "Category",
        options=['All'] + sorted(df['category'].unique().tolist()),
        default=['All']
    )
    
    price_range = st.sidebar.slider(
        "Price Range (Rp)",
        min_value=int(df['price'].min()),
        max_value=int(df['price'].max()),
        value=(int(df['price'].min()), int(df['price'].max())),
        format="Rp %d"
    )
    
    df_filtered = df.copy()
    if 'All' not in selected_category and selected_category:
        df_filtered = df_filtered[df_filtered['category'].isin(selected_category)]
    df_filtered = df_filtered[
        (df_filtered['price'] >= price_range[0]) & 
        (df_filtered['price'] <= price_range[1])
    ]
    
    st.sidebar.markdown("### 🎯 Recommendation Settings")
    
    rec_method = st.sidebar.radio(
        "Recommendation Method",
        ["🌟 Hybrid (Best)", "📊 Semantic Only"],
        help="Hybrid combines semantic similarity with category and price"
    )
    
    num_recommendations = st.sidebar.slider(
        "Number of Recommendations",
        min_value=3,
        max_value=10,
        value=5
    )
    
    diversity_level = st.sidebar.slider(
        "Diversity Level",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.1,
        help="Higher values = more diverse categories"
    )
    
    st.sidebar.markdown("### 📊 Dataset Stats")
    st.sidebar.metric("Total Products", len(df))
    st.sidebar.metric("Filtered Products", len(df_filtered))
    st.sidebar.metric("Categories", df['category'].nunique())
    st.sidebar.metric("Avg Price", f"Rp {df['price'].mean():,.0f}")
    
    tab1, tab2, tab3 = st.tabs(["🎯 Recommendations", "📊 Analytics", "ℹ️ About"])
    
    with tab1:
        st.markdown('<p class="sub-header">Select a Product</p>', unsafe_allow_html=True)
        
        if len(df_filtered) == 0:
            st.warning("⚠️ No products match your filters. Please adjust the filter settings.")
            st.stop()
        
        df_filtered['display_name'] = df_filtered.apply(
            lambda x: f"{x['item_name']} - {x['category']} (Rp {x['price']:,.0f})", 
            axis=1
        )
        
        selected_display = st.selectbox(
            "Choose a product to get recommendations:",
            options=df_filtered['display_name'].tolist(),
            index=0
        )
        
        selected_item = df_filtered[df_filtered['display_name'] == selected_display]['item_name'].iloc[0]
    
        get_recs = st.button("🚀 Get Recommendations") 
        st.markdown('</div>', unsafe_allow_html=True)
        
        if get_recs or selected_item:
            st.markdown('<p class="sub-header">Selected Product</p>', unsafe_allow_html=True)
            
            selected_row = df[df['item_name'] == selected_item].iloc[0]
            display_product_card(selected_row, is_main=True)
            
            st.markdown('<p class="sub-header">Recommended Products</p>', unsafe_allow_html=True)
            
            with st.spinner('Finding perfect matches...'):
                if rec_method == "🌟 Hybrid (Best)":
                    sim_matrix = hybrid_sim
                elif rec_method == "📊 Semantic Only":
                    sim_matrix = cosine_sim
                
                recommendations = get_recommendations(
                    selected_item,
                    df, 
                    sim_matrix,
                    top_n=num_recommendations,
                    diversity_factor=diversity_level
                )
            
            if not recommendations.empty:
                for idx, row in recommendations.iterrows():
                    display_product_card(row)
                
                st.markdown('<p class="sub-header">Recommendation Analysis</p>', unsafe_allow_html=True)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    fig = go.Figure(data=[
                        go.Bar(
                            x=recommendations['rank'].astype(str),
                            y=recommendations['similarity_score'] * 100,
                            text=recommendations['similarity_score'].apply(lambda x: f'{x*100:.1f}%'),
                            textposition='auto',
                            marker=dict(
                                color=recommendations['similarity_score'].values,
                                colorscale='Viridis',
                                showscale=True,
                                colorbar=dict(title="Score")
                            )
                        )
                    ])
                    fig.update_layout(
                        title="Match Scores",
                        xaxis_title="Rank",
                        yaxis_title="Similarity (%)",
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    prices_data = pd.DataFrame({
                        'Product': ['Selected'] + [f'Rec {i}' for i in range(1, len(recommendations)+1)],
                        'Price': [selected_row['price']] + recommendations['price'].tolist()
                    })
                    
                    fig = px.bar(
                        prices_data,
                        x='Product',
                        y='Price',
                        title="Price Comparison",
                        color='Price',
                        color_continuous_scale='Reds'
                    )
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
                

                st.markdown("### 📦 Recommendation Categories")
                cat_dist = recommendations['category'].value_counts()
                fig = px.pie(
                    values=cat_dist.values,
                    names=cat_dist.index,
                    title="Category Distribution in Recommendations"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                st.download_button(
                    label="📥 Download Recommendations",
                    data=recommendations.to_csv(index=False).encode('utf-8'),
                    file_name=f'recommendations_{selected_item}.csv',
                    mime='text/csv',
                )
            else:
                st.error("❌ No recommendations found. This might be due to:")
                st.write("- The product being the only one in its category")
                st.write("- All similar products being filtered out")
                st.write("- Data loading issues")
                
                with st.expander("🔍 Debug Information"):
                    st.write(f"Selected item: {selected_item}")
                    st.write(f"Item exists in df: {selected_item in df['item_name'].values}")
                    st.write(f"DataFrame shape: {df.shape}")
                    st.write(f"Similarity matrix shape: {sim_matrix.shape}")
    
    with tab2:
        st.markdown('<p class="sub-header">Dataset Analytics</p>', unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{len(df)}</h3>
                <p>Total Products</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{df['category'].nunique()}</h3>
                <p>Categories</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Rp {df['price'].mean():,.0f}</h3>
                <p>Avg Price</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{df['shop_name'].nunique()}</h3>
                <p>Shops</p>
            </div>
            """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            cat_counts = df['category'].value_counts().head(10)
            fig = px.pie(
                values=cat_counts.values,
                names=cat_counts.index,
                title="Top 10 Categories"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.histogram(
                df,
                x='price',
                nbins=30,
                title="Price Distribution",
                color_discrete_sequence=['#667eea']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        shop_counts = df['shop_name'].value_counts().head(10)
        fig = px.bar(
            x=shop_counts.index,
            y=shop_counts.values,
            title="Top 10 Shops",
            labels={'x': 'Shop', 'y': 'Products'},
            color=shop_counts.values,
            color_continuous_scale='Turbo'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("### 📋 Product Data Sample")
        st.dataframe(
            df[['item_name', 'category', 'price', 'colour', 'shop_name']].head(20),
            use_container_width=True
        )
    
    with tab3:
        st.markdown('<p class="sub-header">About This System</p>', unsafe_allow_html=True)
        
        st.markdown("""
        ### 🎯 How It Works
        
        This advanced recommendation system uses **IndoBERT embeddings** combined with multiple 
        similarity metrics to provide personalized product recommendations.
        
        #### 🧠 Technology Stack:
        - **IndoBERT**: Pre-trained Indonesian language model for semantic understanding
        - **Cosine Similarity**: Measures semantic similarity between products
        - **Hybrid Approach**: Combines semantic, category, and price similarities
        - **Diversity Algorithm**: Ensures varied recommendations
        
        #### 🌟 Recommendation Methods:
        
        **1. Hybrid (Recommended)**
        - 60% Semantic similarity (text embeddings)
        - 25% Category matching
        - 15% Price similarity
        - Best for balanced recommendations
        
        **2. Semantic Only**
        - 100% Based on product descriptions
        - Best for finding similar styles regardless of category
        
        #### 📊 Features:
        - ✅ Real-time filtering by category and price
        - ✅ Adjustable diversity levels
        - ✅ Interactive visualizations
        - ✅ Export recommendations to CSV
        - ✅ Comprehensive analytics dashboard
        
        #### 👨‍💻 Dataset Info:
        - **Columns**: item_name, description, category, price, colour, shop_name
        - **Embeddings**: 768-dimensional IndoBERT vectors
        - **Processing**: Cleaned, normalized, and optimized for fast retrieval
        
        ---
        
        ### 🚀 Quick Start Guide:
        
        1. **Select a product** from the dropdown (filtered by your preferences)
        2. **Choose recommendation method** in the sidebar
        3. **Adjust settings** (number of recommendations, diversity)
        4. **Click "Get Recommendations"** to see your matches!
        5. **Explore analytics** in the Analytics tab
        
        ---
        
        ### 💡 Tips for Best Results:
        
        - Use **Hybrid method** for the most balanced recommendations
        - Increase **diversity** to explore different product categories
        - Filter by **category** to focus on specific product types
        - Adjust **price range** to match your budget
        
        ---
        
        ### 📝 Technical Details:
        
        ```
        Model: indobenchmark/indobert-base-p1
        Embedding Dimension: 768
        Similarity Metric: Cosine Similarity
        Optimization: Cached similarity matrices
        ```
        
        ---
        

        """)
    
    st.markdown("---")
    st.markdown(
        '<p style="text-align: center; color: #666;">Fashion Recommender System v1.0</p>'
        '<p style="text-align: center; color: #666;">Garent Ecklesia | Github: @GarentEcklesia</p>',
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()