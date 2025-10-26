import streamlit as st
from data.data_loader import DataLoader
from utils.preprocessing import DataPreprocessor
from models.decision_tree import DecisionTreeModel
from visualization.charts import ChartVisualizer
from data_manager import StockDataManager
from sklearn.model_selection import train_test_split
import pandas as pd
from models.knn import KNNModel
from models.linear_regression import LogisticRegressionModel
from models.naive_bayes import NaiveBayesModel
from models.pca import PCAModel
from models.random_forest import RandomForestModel 
import plotly.express as px
import numpy as np

# Set page config
st.set_page_config(
    page_title="Dự Đoán Giá Cổ Phiếu",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    # Header
    st.header('📈 Hệ thống dự đoán giá cổ phiếu', divider='rainbow')
    st.markdown('---')
    
    # Sidebar - Input parameters
    with st.sidebar:
        st.markdown("### ⚙️ Cài đặt thông số")
        st.markdown("---")
        
        # Stock selection
        symbol = st.text_input(
            '📊 Mã cổ phiếu', 
            value='VFS', 
            help='Nhập mã cổ phiếu (VD: VFS, AAPL, BTC...)',
            key="symbol_input"
        )
        
        st.markdown("### 📅 Thời gian dữ liệu")
        
        history_months = st.selectbox(
            '📚 Dữ liệu lịch sử (tháng):', 
            [1, 2, 3, 6], 
            index=2,
            help='Số tháng dữ liệu lịch sử để huấn luyện'
        )
        
        prediction_days = st.selectbox(
            '🔮 Thời gian dự đoán (ngày):', 
            [1, 3, 7, 30, 90], 
            key="timeframe_select", 
            index=1,
            help='Số ngày trong tương lai cần dự đoán'
        )
        
        st.markdown("### 🤖 Mô hình ML")
        
        model_type = st.selectbox(
            '🎯 Chọn mô hình:',
            ['Decision Tree', 'Random Forest', 'KNN', 'Logistic Regression', 'Naive Bayes'],
            key="model_select",
            help='Chọn thuật toán machine learning để dự đoán'
        )
        
        # Model descriptions
        model_descriptions = {
            'Decision Tree': 'Cây quyết định - Dễ hiểu, nhanh',
            'Random Forest': 'Rừng ngẫu nhiên - Mạnh mẽ, chính xác',
            'KNN': 'K-Nearest Neighbors - Theo dữ liệu tương tự',
            'Logistic Regression': 'Hồi quy logistic - Tuyến tính, nhanh',
            'Naive Bayes': 'Naive Bayes - Phân loại xác suất'
        }
        
        st.caption(f"ℹ️ {model_descriptions.get(model_type, '')}")
        
        st.markdown("### 🔧 Tùy chọn nâng cao")
        
        use_pca = st.checkbox(
            '🔬 Sử dụng PCA', 
            value=False,
            help='Giảm chiều dữ liệu để tăng tốc độ và giảm nhiễu'
        )
        
        if use_pca:
            variance_threshold = st.slider(
                '📊 Ngưỡng phương sai PCA', 
                0.8, 0.99, 0.95, 0.01,
                help='Tỷ lệ phương sai tích lũy cần giữ lại'
            )
        
        st.markdown("---")
        predict_button = st.button(
            '🚀 BẮT ĐẦU DỰ ĐOÁN', 
            type='primary',
            use_container_width=True
        )
    
    if predict_button:
        # Khởi tạo quản lý dữ liệu và tải dữ liệu
        data_manager = StockDataManager()
        loader = DataLoader()
        
        # Progress tracker
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Cập nhật dữ liệu cổ phiếu
        status_text.info('🔄 Đang tải dữ liệu cổ phiếu...')
        progress_bar.progress(10)
        
        with st.spinner('Đang tải dữ liệu...'):
            data = data_manager.update_stock_data(symbol, loader, history_months)
        
        if data is not None:
            status_text.success('✅ Dữ liệu đã tải thành công!')
            progress_bar.progress(30)
            
            # Tiền xử lý dữ liệu
            status_text.info('⚙️ Đang xử lý dữ liệu...')
            progress_bar.progress(40)
            
            try:
                preprocessor = DataPreprocessor()
                processed_data = preprocessor.create_features(data)
                
                # Kiểm tra nếu dữ liệu sau xử lý quá ít
                if processed_data.empty or len(processed_data) < 10:
                    status_text.error(f'❌ Không đủ dữ liệu sau xử lý! Chỉ có {len(processed_data)} rows. Hãy thử chọn nhiều dữ liệu lịch sử hơn (ví dụ: 3-6 tháng).')
                    st.stop()
                
                X, y = preprocessor.prepare_data(processed_data, prediction_days)
                
                # Lưu index và tên các features gốc (trước PCA)
                X_index = X.index.copy() if isinstance(X, pd.DataFrame) else None
                original_feature_names = X.columns.tolist() if isinstance(X, pd.DataFrame) else None
                
            except ValueError as e:
                status_text.error(f'❌ Lỗi xử lý dữ liệu: {str(e)}')
                st.error("💡 **Gợi ý:** Hãy thử:\n- Chọn nhiều dữ liệu lịch sử hơn (3-6 tháng)\n- Chọn mã cổ phiếu khác có nhiều dữ liệu hơn")
                st.stop()
            
            # Áp dụng PCA nếu được chọn
            if use_pca:
                status_text.info('🔬 Đang áp dụng PCA...')
                progress_bar.progress(50)
                
                pca_model = PCAModel(variance_threshold=variance_threshold)
                pca_model.train(X, y)
                X = pca_model.transform(X)
                
                # Hiển thị phân tích PCA trong expander
                with st.expander('📊 Phân tích PCA', expanded=False):
                    pca_info = pca_model.get_feature_importance()
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Số thành phần", pca_info['n_components'])
                    with col2:
                        st.metric(
                            "Tỷ lệ phương sai", 
                            f"{np.sum(pca_info['explained_variance_ratio']):.1%}"
                        )
                    
                    # Vẽ biểu đồ tỷ lệ phương sai giải thích tích lũy
                    fig_pca = px.line(
                        y=np.cumsum(pca_info['explained_variance_ratio']),
                        title='Tỷ lệ phương sai tích lũy',
                        labels={'index': 'Số lượng thành phần', 'value': 'Tỷ lệ phương sai tích lũy'}
                    )
                    fig_pca.update_layout(height=300)
                    st.plotly_chart(fig_pca, use_container_width=True)
            
            # Chia tập dữ liệu
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, shuffle=False
            )
            
            # Chọn và huấn luyện mô hình
            status_text.info(f'🤖 Đang huấn luyện mô hình {model_type}...')
            progress_bar.progress(60)
            
            with st.spinner('Đang huấn luyện mô hình (có thể mất vài phút)...'):
                if model_type == 'Decision Tree':
                    model = DecisionTreeModel()
                elif model_type == 'KNN':
                    model = KNNModel()
                elif model_type == 'Logistic Regression':
                    model = LogisticRegressionModel()
                elif model_type == 'Naive Bayes':
                    model = NaiveBayesModel()
                else:  # Random Forest
                    model = RandomForestModel()
                
                model.train(X_train, y_train)
            
            progress_bar.progress(80)
            status_text.info('🎯 Đang tạo dự đoán...')

            # Tạo dự đoán cho toàn bộ dataset
            # Sử dụng X_index (đã lưu trước khi PCA) hoặc X.index (nếu không PCA)
            current_index = X_index if X_index is not None else (X.index if hasattr(X, 'index') else None)
            
            if current_index is None:
                raise ValueError("Không thể xác định index cho dự đoán")
            
            historical_predictions = pd.DataFrame(index=current_index)
            
            # Lấy close prices từ processed_data tương ứng với index
            historical_predictions['predicted_close'] = processed_data.loc[current_index, 'close']
            
            # Dự đoán cho toàn bộ dataset (X ban đầu, trước khi chia train/test)
            historical_predictions['predicted_direction'] = model.predict(X)
            historical_predictions['actual_direction'] = y
            
            # Tính toán giá dự đoán lịch sử
            for i in range(len(historical_predictions)-1):
                if historical_predictions['predicted_direction'].iloc[i] == 1:
                    historical_predictions['predicted_close'].iloc[i+1] = \
                        historical_predictions['predicted_close'].iloc[i] * 1.01
                else:
                    historical_predictions['predicted_close'].iloc[i+1] = \
                        historical_predictions['predicted_close'].iloc[i] * 0.99
            
            # Tạo ngày và dự đoán tương lai
            # Lấy last_date từ current_index
            last_date = current_index[-1]
            future_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=prediction_days,
                freq='B'
            )
            
            # Tạo đặc trưng cho dự đoán tương lai
            # Lấy last record từ processed_data với index cuối cùng
            last_record = processed_data.loc[current_index[-1]]
            
            if use_pca:
                # Nếu dùng PCA, X là numpy array
                # Lấy record cuối cùng: X[-1]
                future_features = np.tile(X[-1], (len(future_dates), 1))
            else:
                # Nếu không dùng PCA, X là DataFrame
                feature_columns = X.columns.tolist()
                future_features = pd.DataFrame(index=future_dates)
                for feature in feature_columns:
                    if feature in last_record:
                        future_features[feature] = last_record[feature]
                    else:
                        # Nếu feature không có trong last_record, sử dụng giá trị từ X
                        future_features[feature] = X[feature].iloc[-1]
            
            # Dự đoán tương lai
            future_predictions = model.predict(future_features)
            
            # Tính toán giá dự đoán tương lai
            # Lấy giá cuối cùng từ historical_predictions (đã khớp với X.index)
            last_price = historical_predictions['predicted_close'].iloc[-1]
            predicted_prices = [last_price]
            for pred in future_predictions:
                next_price = predicted_prices[-1] * (1.01 if pred == 1 else 0.99)
                predicted_prices.append(next_price)
            
            # Tạo DataFrame dự đoán
            pred_df = pd.DataFrame(index=future_dates)
            pred_df['predicted_close'] = predicted_prices[1:]
            
            progress_bar.progress(100)
            status_text.success('✅ Hoàn thành!')
            st.balloons()
            
            # Tính accuracy
            accuracy = (model.predict(X_test) == y_test).mean()
            
            # === HIỂN THỊ KẾT QUẢ ===
            st.markdown('---')
            st.markdown('## 📊 KẾT QUẢ DỰ ĐOÁN')
            
            # Hiển thị metrics trong columns
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    '📊 Mã cổ phiếu', 
                    symbol
                )
            
            with col2:
                st.metric(
                    '✅ Độ chính xác', 
                    f'{accuracy:.1%}'
                )
            
            with col3:
                last_price = processed_data['close'].iloc[-1]
                st.metric(
                    '💰 Giá hiện tại', 
                    f'${last_price:.2f}'
                )
            
            with col4:
                predicted_price = pred_df['predicted_close'].iloc[-1]
                change = ((predicted_price - last_price) / last_price) * 100
                st.metric(
                    '🔮 Giá dự đoán cuối', 
                    f'${predicted_price:.2f}',
                    delta=f'{change:+.2f}%'
                )
            
            st.markdown('---')
            
            # Chart section
            st.markdown('### 📈 Biểu đồ dự đoán')
            chart = ChartVisualizer.create_stock_prediction_chart(
                processed_data.tail(30),
                pred_df,
                symbol,
                historical_predictions.tail(30)
            )
            st.plotly_chart(chart, use_container_width=True)
            
            # Tabs for detailed information
            tab1, tab2, tab3 = st.tabs(['📋 Dự đoán chi tiết', '📈 Model Info', 'ℹ️ Dữ liệu'])
            
            with tab1:
                st.markdown('#### 🔮 Giá dự đoán cho tương lai')
                
                # Create a nice table
                pred_display = pred_df.copy()
                pred_display['Ngày'] = pred_display.index.strftime('%Y-%m-%d')
                pred_display['Giá dự đoán ($)'] = pred_display['predicted_close'].apply(lambda x: f'${x:.2f}')
                pred_display = pred_display[['Ngày', 'Giá dự đoán ($)']]
                
                st.dataframe(pred_display, use_container_width=True, hide_index=True)
                
                # Summary statistics
                with st.expander('📊 Thống kê dự đoán', expanded=False):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric('Giá tối thiểu', f'${pred_df["predicted_close"].min():.2f}')
                    with col2:
                        st.metric('Giá trung bình', f'${pred_df["predicted_close"].mean():.2f}')
                    with col3:
                        st.metric('Giá tối đa', f'${pred_df["predicted_close"].max():.2f}')
            
            with tab2:
                st.markdown('#### 🤖 Thông tin mô hình')
                
                # Model info columns
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown('##### ⚙️ Cài đặt')
                    st.write(f"**Mô hình:** {model_type}")
                    st.write(f"**Dữ liệu lịch sử:** {history_months} tháng")
                    st.write(f"**Thời gian dự đoán:** {prediction_days} ngày")
                    st.write(f"**Sử dụng PCA:** {'Có' if use_pca else 'Không'}")
                
                with col2:
                    st.markdown('##### 📊 Hiệu suất')
                    st.write(f"**Độ chính xác:** {accuracy:.2%}")
                    st.write(f"**Số mẫu train:** {len(X_train)}")
                    st.write(f"**Số mẫu test:** {len(X_test)}")
                
                # Model-specific information
                with st.expander('🔍 Chi tiết mô hình', expanded=False):
                    # Xác định feature names để hiển thị
                    if use_pca:
                        feature_names = [f'PC{i+1}' for i in range(X.shape[1])]
                    else:
                        feature_names = original_feature_names if original_feature_names else list(range(X.shape[1]))
                    
                    if model_type == 'KNN':
                        st.json(model.get_best_params())
                    elif model_type == 'Logistic Regression':
                        feature_importance = model.get_feature_importance(feature_names)
                        st.write('**Độ quan trọng đặc trưng:**')
                        st.json(feature_importance)
                    elif model_type == 'Naive Bayes':
                        priors = model.evaluate_priors()
                        st.write('**Xác suất tiên nghiệm:**')
                        st.json(priors)
                    elif model_type == 'Random Forest':
                        st.markdown('##### 🌳 Feature Importance')
                        feature_importance = model.get_feature_importance(feature_names)
                        fig_importance = px.bar(
                            feature_importance.head(10),
                            x='importance',
                            y='feature',
                            orientation='h',
                            title='Top 10 đặc trưng quan trọng nhất'
                        )
                        fig_importance.update_layout(height=400)
                        st.plotly_chart(fig_importance, use_container_width=True)
            
            with tab3:
                st.markdown('#### ℹ️ Thông tin dữ liệu')
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        '📅 Từ ngày', 
                        data.index.min().strftime('%Y-%m-%d')
                    )
                
                with col2:
                    st.metric(
                        '📅 Đến ngày', 
                        data.index.max().strftime('%Y-%m-%d')
                    )
                
                with col3:
                    st.metric(
                        '📊 Tổng số ngày', 
                        len(data)
                    )
                
                with st.expander('📋 Xem dữ liệu gốc', expanded=False):
                    st.dataframe(
                        data.tail(20)[['open', 'high', 'low', 'close', 'volume']],
                        use_container_width=True
                    )

        else:
            st.error('Không thể lấy dữ liệu cổ phiếu. Vui lòng kiểm tra mã cổ phiếu và thử lại.')

if __name__ == "__main__":
    main()
