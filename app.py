import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from flask import Flask, request, jsonify # 導入 Flask 相關模組
from flask_cors import CORS # 導入 CORS

# 初始化 Flask 應用
app = Flask(__name__)
CORS(app) # 在應用程式實例上啟用 CORS

class ML_BaccaratModel:
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.history = []
        self.model = XGBClassifier(n_estimators=100, random_state=42)
        self.le = LabelEncoder()
        self.is_trained = False
        # 擬合 LabelEncoder，確保包含所有可能的標籤
        self.le.fit(["庄", "闲", "和"])

    def _create_features(self, data):
        """將歷史數據轉為特徵向量"""
        X, y = [], []
        # 確保數據長度足夠創建特徵
        if len(data) < self.window_size + 1:
            return np.array([]), np.array([])
            
        for i in range(len(data) - self.window_size):
            # 取窗口內的數據作為特徵
            features = data[i:i+self.window_size]
            # 下一個結果作為標籤
            label = data[i+self.window_size]
            X.append(features)
            y.append(label)
        return np.array(X), np.array(y)

    def fit(self, new_history):
        try:
            # 檢查是否有新數據
            if not new_history:
                return
            
            # 過濾無效標籤，只保留「庄」、「闲」、「和」
            # 這能防止 LabelEncoder 因未知標籤而報錯
            clean_history = [item for item in new_history if item in self.le.classes_]
            if not clean_history:
                print("fit 方法：新歷史數據中無有效標籤，已過濾。")
                return

            # 轉換文字為數字
            # 將 LabelEncoder 的轉換操作放入 try-except 塊中
            try:
                numeric_history = self.le.transform(clean_history).tolist()
            except ValueError as e:
                print(f"fit 方法：LabelEncoder 轉換錯誤：{e}。無效數據已過濾。")
                return
                
            self.history.extend(numeric_history)
            
            # 當歷史數據足夠時才訓練模型
            if len(self.history) >= self.window_size * 2: # 使用 >= 確保足夠的訓練數據
                X, y = self._create_features(self.history)
                if len(X) > 0 and len(y) > 0: # 確保有特徵和標籤可以訓練
                    try:
                        self.model.fit(X, y)
                        self.is_trained = True
                    except Exception as e:
                        print(f"fit 方法：模型訓練錯誤：{e}")
                else:
                    print("fit 方法：訓練數據不足或無效，無法訓練模型。")
        except Exception as e:
            print(f"fit 方法：外部錯誤處理：{e}")

    def predict(self):
        try:
            # 如果沒有歷史數據，直接返回預設值
            if not self.history:
                return "庄", 0.5
                
            if not self.is_trained or len(self.history) < self.window_size:
                # 使用簡單統計，確保數組有效，並處理空 history 的情況
                # minlength 確保 bincount 輸出陣列長度至少為類別數，避免索引錯誤
                counts = np.bincount(self.history, minlength=len(self.le.classes_))
                # 確保 counts.sum() > 0 避免除以零
                prediction_num = np.argmax(counts) if counts.sum() > 0 else 0
                confidence = counts[prediction_num] / len(self.history) if len(self.history) > 0 else 0.5
                return self.le.inverse_transform([prediction_num])[0], float(confidence)
                
            # 使用模型預測
            recent_features = np.array(self.history[-self.window_size:]).reshape(1, -1)
            
            prediction_num = self.model.predict(recent_features)[0]
            proba = self.model.predict_proba(recent_features)[0]
            confidence = float(proba[prediction_num])
            
            return self.le.inverse_transform([prediction_num])[0], confidence
                
        except Exception as e:
            print(f"predict 方法：預測錯誤或回退錯誤：{e}")
            # 回退到簡單統計
            if not self.history: # 如果歷史數據仍是空的
                return "庄", 0.5
            counts = np.bincount(self.history, minlength=len(self.le.classes_))
            prediction_num = np.argmax(counts) if counts.sum() > 0 else 0
            confidence = counts[prediction_num] / len(self.history) if len(self.history) > 0 else 0.5
            return self.le.inverse_transform([prediction_num])[0], float(confidence)

# 創建模型實例
model = ML_BaccaratModel()

@app.route('/')
def home():
    return "百家樂預測模型服務已啟動！"

@app.route('/predict', methods=['POST'])
def predict_baccarat():
    try:
        data = request.json
        if not data or 'history' not in data:
            return jsonify({"error": "請提供 'history' 列表"}), 400
        
        game_history = data['history']
        
        # 這裡的過濾已移至 model.fit 方法內部處理，以保持統一性
        # valid_history = [x for x in game_history if x in ["庄", "闲", "和"]]
        
        # 更新模型
        model.fit(game_history) # 直接傳入原始 game_history，fit 內部會處理過濾
        
        # 進行預測
        prediction, confidence = model.predict()
        
        return jsonify({
            "prediction": prediction,
            "confidence": confidence,
            "is_trained": model.is_trained
        })
        
    except Exception as e:
        print(f"predict 路由發生錯誤: {e}") # 輸出到日誌
        return jsonify({"error": f"伺服器錯誤: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
