import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='mean')
        
    def create_features(self, data):
        """Create technical indicators for prediction"""
        df = data.copy()
        
        # Điều chỉnh window sizes dựa trên số lượng dữ liệu
        data_len = len(df)
        
        # Dynamic window sizes
        sma_short = min(5, max(3, data_len // 6))
        sma_long = min(20, max(5, data_len // 2))
        rsi_period = min(14, max(7, data_len // 3))
        volatility_window = min(20, max(5, data_len // 3))
        
        # Basic technical indicators với dynamic windows
        df['SMA_5'] = df['close'].rolling(window=sma_short).mean()
        df['SMA_20'] = df['close'].rolling(window=sma_long).mean()
        df['RSI'] = self.calculate_rsi(df['close'], period=rsi_period)
        df['MACD'] = self.calculate_macd(df['close'])
        df['VOL_MA'] = df['volume'].rolling(window=min(10, max(5, data_len // 3))).mean()
        
        # Additional technical indicators
        df['Bollinger_Upper'], df['Bollinger_Lower'] = self.calculate_bollinger_bands(df['close'], window=sma_long)
        df['ATR'] = self.calculate_atr(df['high'], df['low'], df['close'], period=min(14, max(5, data_len // 3)))
        df['OBV'] = self.calculate_obv(df['close'], df['volume'])
        
        # Price changes and momentum
        df['price_change'] = df['close'].pct_change()
        df['price_change_5'] = df['close'].pct_change(periods=min(5, data_len // 6))
        df['price_change_20'] = df['close'].pct_change(periods=min(20, sma_long))
        df['momentum'] = df['close'] / df['close'].shift(min(5, data_len // 6)) - 1
        
        # Volatility features
        df['volatility'] = df['price_change'].rolling(window=volatility_window).std()
        df['volume_change'] = df['volume'].pct_change()
        
        # Target variable
        df['future_change'] = df['price_change'].shift(-1)
        
        # Dropna - chỉ loại bỏ những rows có NaN cho features quan trọng nhất
        # Giữ lại càng nhiều dữ liệu càng tốt
        essential_features = [col for col in ['close', 'SMA_5', 'price_change', 'future_change'] if col in df.columns]
        
        if essential_features:
            df_cleaned = df.dropna(subset=essential_features)
        else:
            df_cleaned = df.dropna()
        
        return df_cleaned
    
    def prepare_data(self, data, prediction_days):
        """Prepare features and target for training"""
        df = data.copy()
        
        # Features for prediction
        feature_columns = [
            'SMA_5', 'SMA_20', 'RSI', 'MACD', 'VOL_MA',
            'Bollinger_Upper', 'Bollinger_Lower', 'ATR', 'OBV',
            'price_change', 'price_change_5', 'price_change_20',
            'momentum', 'volatility', 'volume_change'
        ]
        
        # Chỉ lấy những features có sẵn trong df
        available_features = [col for col in feature_columns if col in df.columns]
        
        if not available_features:
            raise ValueError("Không có features nào khả dụng. Dữ liệu không đủ.")
        
        X = df[available_features]
        
        # Target: 1 if price goes up, 0 if price goes down
        y = (df['future_change'] > 0).astype(int)
        
        # Loại bỏ NaN - dropna đồng thời trên cả X và y
        valid_idx = X.dropna().index
        
        if len(valid_idx) == 0:
            raise ValueError("Không có dữ liệu hợp lệ sau khi loại bỏ NaN. Hãy chọn nhiều dữ liệu lịch sử hơn.")
        
        X = X.loc[valid_idx]
        y = y.loc[valid_idx]
        
        # Normalize features
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=available_features, index=X.index)
        
        return X_scaled, y
    
    def calculate_rsi(self, prices, period=14):
        """Calculate Relative Strength Index"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    
    def calculate_macd(self, prices, fast=12, slow=26, signal=9):
        """Calculate MACD indicator"""
        exp1 = prices.ewm(span=fast, adjust=False).mean()
        exp2 = prices.ewm(span=slow, adjust=False).mean()
        macd = exp1 - exp2
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        return macd - signal_line
    
    def calculate_bollinger_bands(self, prices, window=20, num_std=2):
        """Calculate Bollinger Bands"""
        sma = prices.rolling(window=window).mean()
        std = prices.rolling(window=window).std()
        upper_band = sma + (std * num_std)
        lower_band = sma - (std * num_std)
        return upper_band, lower_band
    
    def calculate_atr(self, high, low, close, period=14):
        """Calculate Average True Range"""
        high_low = high - low
        high_close = np.abs(high - close.shift())
        low_close = np.abs(low - close.shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        return true_range.rolling(window=period).mean()
    
    def calculate_obv(self, close, volume):
        """Calculate On-Balance Volume"""
        price_change = close.diff()
        obv = pd.Series(index=close.index, dtype=float)
        obv.iloc[0] = volume.iloc[0]
        
        for i in range(1, len(close)):
            if price_change.iloc[i] > 0:
                obv.iloc[i] = obv.iloc[i-1] + volume.iloc[i]
            elif price_change.iloc[i] < 0:
                obv.iloc[i] = obv.iloc[i-1] - volume.iloc[i]
            else:
                obv.iloc[i] = obv.iloc[i-1]
                
        return obv