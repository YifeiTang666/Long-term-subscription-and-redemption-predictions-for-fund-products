import os
import pickle
import json
import pandas as pd
import numpy as np
import torch
import gc
from datetime import datetime, timedelta
from openai import OpenAI
from transformers import AutoTokenizer, AutoModel
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_percentage_error
import xgboost as xgb
import catboost as cb
import warnings

warnings.filterwarnings("ignore")


def call_deepseek_api(prompt, model_name="deepseek-reasoner", temperature=0.7):
    """DeepSeek API调用函数"""
    client = OpenAI(
        api_key="sk-1b69f41fec8641619bf362c9a0f0c395",
        base_url="https://api.deepseek.com",
    )
    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            extra_body={"enable_thinking": False},
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        print(f"API调用失败: {e}")
        return None


def generate_enhanced_llm_features(
    df, cache_path="enhanced_llm_features.pkl", max_retries=3
):
    """
    增强版LLM特征生成：添加情感分析和市场情绪特征
    四阶段提示工程：
    1. 基金描述生成
    2. 结构化标签提取
    3. 情感和风险评估
    4. 嵌入向量生成
    """
    llm_records = []
    fund_features = {}

    print("使用增强版LLM生成基金特征...")

    for fund_code in df["fund_code"].unique():
        print(f"处理基金: {fund_code}")
        record = {"fund_code": fund_code, "prompts": [], "responses": []}

        # 第一阶段：生成基金描述
        desc_prompt = f"""
        你是一名专业的金融分析师，需要为基金代码 {fund_code} 创建详细描述。
        请基于基金代码结构生成合理描述，包括：
        1. 基金类型和投资策略
        2. 主要投资方向和行业分布
        3. 风险收益特征和历史表现
        4. 目标投资者和适用场景
        5. 资产配置和投资理念
        
        要求专业、客观，不少于200字。
        """

        record["prompts"].append(desc_prompt)
        fund_desc = None
        for attempt in range(max_retries):
            fund_desc = call_deepseek_api(desc_prompt)
            if fund_desc and len(fund_desc) > 150:
                break
            print(f"描述生成失败，重试 {attempt+1}/{max_retries}")

        if not fund_desc:
            fund_desc = f"多元化投资基金，采用均衡配置策略，适合中等风险投资者"

        record["responses"].append(fund_desc)

        # 第二阶段：提取结构化标签
        label_prompt = f"""
        根据基金描述提取结构化信息：
        {fund_desc}
        
        请提取JSON格式数据，包含：
        1. fund_type: 基金类型（股票型、债券型、混合型、指数型、QDII、货币型、量化型）
        2. risk_level: 风险等级（低风险、中低风险、中风险、中高风险、高风险）
        3. main_industry: 主要行业（科技、金融、消费、医疗、能源、工业、地产、其他）
        4. investment_style: 投资风格（成长型、价值型、平衡型、量化型、主题型）
        5. liquidity: 流动性（高、中、低）
        6. market_cap_focus: 市值偏好（大盘、中盘、小盘、全市场）
        """

        record["prompts"].append(label_prompt)
        labels_json = None
        for attempt in range(max_retries):
            labels_str = call_deepseek_api(label_prompt, temperature=0.3)
            if labels_str:
                labels_str = (
                    labels_str.replace("```json", "").replace("```", "").strip()
                )
                try:
                    labels_json = json.loads(labels_str)
                    break
                except:
                    pass

        if not labels_json:
            labels_json = {
                "fund_type": "混合型",
                "risk_level": "中风险",
                "main_industry": "其他",
                "investment_style": "平衡型",
                "liquidity": "中",
                "market_cap_focus": "全市场",
            }

        record["responses"].append(labels_json)

        # 第三阶段：情感和市场情绪分析
        sentiment_prompt = f"""
        基于基金描述进行情感和市场适应性分析：
        {fund_desc}
        
        请评估并返回JSON格式：
        1. market_sentiment: 市场情绪适应性（乐观、中性、谨慎、悲观）
        2. volatility_tolerance: 波动容忍度（高、中、低）
        3. economic_sensitivity: 经济敏感性（高敏感、中敏感、低敏感）
        4. trend_following: 趋势跟随性（强、中、弱）
        5. defensive_score: 防御性评分（1-10分）
        6. growth_potential: 成长潜力（高、中、低）
        """

        record["prompts"].append(sentiment_prompt)
        sentiment_json = None
        for attempt in range(max_retries):
            sentiment_str = call_deepseek_api(sentiment_prompt, temperature=0.4)
            if sentiment_str:
                sentiment_str = (
                    sentiment_str.replace("```json", "").replace("```", "").strip()
                )
                try:
                    sentiment_json = json.loads(sentiment_str)
                    break
                except:
                    pass

        if not sentiment_json:
            sentiment_json = {
                "market_sentiment": "中性",
                "volatility_tolerance": "中",
                "economic_sensitivity": "中敏感",
                "trend_following": "中",
                "defensive_score": 5,
                "growth_potential": "中",
            }

        record["responses"].append(sentiment_json)

        # 第四阶段：生成多维嵌入向量
        tokenizer = AutoTokenizer.from_pretrained(
            "distilbert-base-uncased"
        )  # 分词器，负责把原始文本 → token ids、attention mask 等张量输入
        model = AutoModel.from_pretrained("distilbert-base-uncased")  # 英文模型

        # 描述嵌入
        inputs = tokenizer(
            fund_desc,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        )
        with torch.no_grad():
            outputs = model(**inputs)
            desc_embeddings = outputs.last_hidden_state.mean(dim=1).numpy()[0]

        # 标签文本嵌入
        label_text = f"{labels_json['fund_type']} {labels_json['investment_style']} {labels_json['main_industry']}"  # 为啥其他三个标签不做嵌入
        inputs = tokenizer(
            label_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        )
        with torch.no_grad():
            outputs = model(**inputs)
            label_embeddings = outputs.last_hidden_state.mean(dim=1).numpy()[0]

        # 释放资源
        del tokenizer, model
        torch.cuda.empty_cache()
        gc.collect()

        # 存储特征
        fund_features[fund_code] = {
            "description": fund_desc,
            "labels": labels_json,
            "sentiment": sentiment_json,
            "desc_embeddings": desc_embeddings,
            "label_embeddings": label_embeddings,
        }
        llm_records.append(record)  # 存模型中间输出结果

    # 构建增强特征DataFrame（把fund_features这个双层字典格式转换成数据框)
    features_data = []
    for fund_code, feat in fund_features.items():
        # 描述嵌入特征
        desc_embed_features = {
            f"desc_embed_{i}": val for i, val in enumerate(feat["desc_embeddings"])
        }
        # 标签嵌入特征
        label_embed_features = {
            f"label_embed_{i}": val for i, val in enumerate(feat["label_embeddings"])
        }

        # 结构化标签特征
        label_features = {
            "fund_type": feat["labels"].get(
                "fund_type", "混合型"
            ),  # 第二个参数是当第一个参数不存在时的返回值
            "risk_level": feat["labels"].get("risk_level", "中风险"),
            "main_industry": feat["labels"].get("main_industry", "其他"),
            "investment_style": feat["labels"].get("investment_style", "平衡型"),
            "liquidity": feat["labels"].get("liquidity", "中"),
            "market_cap_focus": feat["labels"].get("market_cap_focus", "全市场"),
        }

        # 情感特征
        sentiment_features = {
            "market_sentiment": feat["sentiment"].get("market_sentiment", "中性"),
            "volatility_tolerance": feat["sentiment"].get("volatility_tolerance", "中"),
            "economic_sensitivity": feat["sentiment"].get(
                "economic_sensitivity", "中敏感"
            ),
            "trend_following": feat["sentiment"].get("trend_following", "中"),
            "defensive_score": feat["sentiment"].get("defensive_score", 5),
            "growth_potential": feat["sentiment"].get("growth_potential", "中"),
        }

        features_data.append(
            {
                "fund_code": fund_code,
                **desc_embed_features,
                **label_embed_features,
                **label_features,
                **sentiment_features,
            }
        )

    features_df = pd.DataFrame(features_data)

    # 保存缓存
    cache_data = {
        "fund_codes": df["fund_code"].unique().tolist(),
        "features": features_df,
        "llm_records": llm_records,
        "timestamp": datetime.now().isoformat(),
    }

    with open(cache_path, "wb") as f:
        pickle.dump(cache_data, f)  # 使用pickle把大模型提取的特征缓存成二进制数据
    print(f"增强LLM特征已缓存至: {cache_path}")

    # 合并特征
    df = df.merge(features_df, on="fund_code", how="left")
    return df


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """添加技术指标特征"""
    df = df.sort_values(["fund_code", "transaction_date"]).copy()

    # 为申购和赎回分别计算技术指标
    for target in ["apply_amt", "redeem_amt"]:
        # 移动平均线
        for window in [5, 10, 20, 30]:
            df[f"{target}_ma_{window}"] = df.groupby("fund_code")[target].transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )  # transform保证结果和原df行数一样，min_periods=1表示有1个观测值就开始计算移动平均，过去期数不到时，直接算那几期的平均

        # 相对强弱指数RSI
        def calculate_rsi(series, window=14):
            delta = series.diff()
            gain = (
                (delta.where(delta > 0, 0)).rolling(window=window).mean()
            )  # 当不满14期时，gain和loss都是空值，rs和rsi都是空值，用50回填
            loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
            rs = (
                gain / loss
            )  # 相对强度（window=14是金融中相对强弱指数RSI计算的默认值，涨幅/跌幅）
            rsi = 100 - (100 / (1 + rs))  # 增函数，[0,100]
            return rsi.fillna(50)  # rs=1(涨幅=跌幅)，此时rsi=50

        df[f"{target}_rsi_14"] = df.groupby("fund_code")[target].transform(
            calculate_rsi
        )

        # 布林带指标
        for window in [10, 20]:
            rolling_mean = df.groupby("fund_code")[target].transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )
            rolling_std = df.groupby("fund_code")[target].transform(
                lambda x: x.rolling(window, min_periods=1).std()
            )
            df[f"{target}_bb_upper_{window}"] = rolling_mean + (rolling_std * 2)
            df[f"{target}_bb_lower_{window}"] = rolling_mean - (rolling_std * 2)
            df[f"{target}_bb_position_{window}"] = (
                df[target] - df[f"{target}_bb_lower_{window}"]
            ) / (
                df[f"{target}_bb_upper_{window}"] - df[f"{target}_bb_lower_{window}"]
            )  # 申购量=上轨，布林带=1，申购量=下轨，布林带=0，申购量=（上轨+下轨）/2，布林带=0.5，衡量市场波动强度（上下轨是正常波动范围内的两个界限）

        # 动量指标
        for period in [5, 10, 20]:
            df[f"{target}_momentum_{period}"] = df.groupby("fund_code")[
                target
            ].transform(lambda x: x / x.shift(period) - 1)

    return df


def add_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    """添加波动率特征"""
    df = df.sort_values(["fund_code", "transaction_date"]).copy()

    for target in ["apply_amt", "redeem_amt"]:
        # 历史波动率
        for window in [7, 14, 30]:
            returns = df.groupby("fund_code")[
                target
            ].pct_change()  # 该函数等价于x / x.shift(period) - 1 （period=1）
            df[f"{target}_volatility_{window}"] = returns.groupby(
                df["fund_code"]
            ).transform(
                lambda x: x.rolling(window, min_periods=2).std() * np.sqrt(252)
            )  # pandas是计算的样本标准差，所以至少要2个数，日收益率标准差——》年化收益率标准差（年化波动率）

        # 波动率偏度和峰度
        returns = df.groupby("fund_code")[target].pct_change()
        for window in [14, 30]:
            df[f"{target}_skew_{window}"] = returns.groupby(df["fund_code"]).transform(
                lambda x: x.rolling(window, min_periods=3).skew()
            )  # 偏度（三阶中心矩）衡量分布对称性，偏度>0,分布右偏；偏度<0,分布左偏
            df[f"{target}_kurtosis_{window}"] = returns.groupby(
                df["fund_code"]
            ).transform(
                lambda x: x.rolling(window, min_periods=4).apply(lambda y: y.kurtosis())
            )  # 峰度（四阶中心矩）衡量尾部异常，峰度高，尾部概率大，极端事件易发生

    return df


def add_cross_features(df: pd.DataFrame) -> pd.DataFrame:
    """添加交叉特征"""
    # 申购赎回比率特征
    df["apply_redeem_ratio"] = df["apply_amt"] / (df["redeem_amt"] + 1e-6)
    df["net_flow"] = df["apply_amt"] - df["redeem_amt"]
    df["total_flow"] = df["apply_amt"] + df["redeem_amt"]

    # UV交叉特征（反应用户对基金的关注度，uv_key_page_1表示在基金申赎界面1的浏览人数）
    df["uv_total"] = df["uv_key_page_1"] + df["uv_key_page_2"] + df["uv_key_page_3"]
    df["uv_conversion_rate"] = df["total_flow"] / (df["uv_total"] + 1e-6)

    # 时间相关交叉特征
    df["month_dow_interaction"] = df["month"] * df["dow"]  # 月份-星期几交互
    df["is_month_end"] = (df["dom"] >= 28).astype(int)  # 是否为月底
    df["is_quarter_end"] = df["month"].isin([3, 6, 9, 12]).astype(int)  # 是否为季度末

    return df


def dynamic_feature_selection(X_train, y_train, feature_names, top_k=100):
    """动态特征选择：基于重要性的自适应筛选"""
    # 使用LightGBM进行特征重要性评估
    lgb_model = lgb.LGBMRegressor(
        n_estimators=100, learning_rate=0.1, num_leaves=31, random_state=42, verbose=-1
    )
    lgb_model.fit(X_train, y_train)

    # 获取特征重要性
    importance_scores = lgb_model.feature_importances_
    feature_importance = list(zip(feature_names, importance_scores))
    feature_importance.sort(key=lambda x: x[1], reverse=True)

    # 选择top_k重要特征
    selected_features = [feat[0] for feat in feature_importance[:top_k]]

    print(
        f"动态特征选择：从{len(feature_names)}个特征中选择了{len(selected_features)}个重要特征"
    )
    return selected_features, feature_importance


class EnsemblePredictor:
    """集成学习预测器：Stacking + Blending"""

    def __init__(self):
        # 基础模型
        self.base_models = {
            "lgb": lgb.LGBMRegressor(
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1,
            ),
            "xgb": xgb.XGBRegressor(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbosity=0,
            ),
            "cb": cb.CatBoostRegressor(
                iterations=500,
                learning_rate=0.05,
                depth=6,
                random_state=42,
                verbose=False,
            ),
            "rf": RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_split=10,
                random_state=42,
                n_jobs=-1,
            ),
        }

        # 元学习器（Ridge是带正则的线性加权器）
        self.meta_model = Ridge(alpha=1.0)
        self.stacked_features = None  # 堆叠特征为各基础非线性模型预测值的组合

    def fit_stacking(self, X_train, y_train, cv_folds=5):
        """Stacking训练"""
        print("开始Stacking训练...")
        kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=42)

        # 存储基础模型的交叉验证预测
        stacked_features = np.zeros((X_train.shape[0], len(self.base_models)))

        for fold, (train_idx, val_idx) in enumerate(kfold.split(X_train)):
            print(f"训练第{fold+1}折...")
            X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_fold_train = y_train.iloc[train_idx]

            for i, (name, model) in enumerate(self.base_models.items()):
                # 克隆模型并训练
                fold_model = model.__class__(**model.get_params())
                fold_model.fit(X_fold_train, y_fold_train)

                # 预测验证集
                val_pred = fold_model.predict(X_fold_val)
                stacked_features[val_idx, i] = val_pred

        # 训练元学习器
        self.meta_model.fit(stacked_features, y_train)
        self.stacked_features = stacked_features

        # 使用全量数据重新训练基础模型
        for name, model in self.base_models.items():
            print(f"全量训练{name}模型...")
            model.fit(X_train, y_train)

    def predict_stacking(self, X_test):
        """Stacking预测"""
        # 获取基础模型预测
        base_predictions = np.zeros((X_test.shape[0], len(self.base_models)))

        for i, (name, model) in enumerate(self.base_models.items()):
            base_predictions[:, i] = model.predict(X_test)

        # 元学习器预测
        final_pred = self.meta_model.predict(base_predictions)
        return final_pred

    def get_feature_importance(self):
        """获取特征重要性"""
        importance_dict = {}
        for name, model in self.base_models.items():
            if hasattr(model, "feature_importances_"):
                importance_dict[name] = model.feature_importances_
        return importance_dict


def enhanced_train_and_validate(df, last_train_date, last_validation_date):
    """增强版训练和验证"""
    # 数据分割
    train_df = df[df["transaction_date"] <= last_train_date].copy()
    validation_df = df[
        (df["transaction_date"] > last_train_date)
        & (df["transaction_date"] <= last_validation_date)
    ].copy()

    # 特征列（排除目标列和标识列）
    exclude_cols = [
        "fund_code",
        "transaction_date",
        "apply_amt",
        "redeem_amt",
        "uv_key_page_1",
        "uv_key_page_2",
        "uv_key_page_3",
    ]
    feature_cols = [col for col in df.columns if col not in exclude_cols]

    X_train, X_val = train_df[feature_cols], validation_df[feature_cols]

    # 训练申购模型
    print("训练增强版申购模型...")
    y_train_apply, y_val_apply = train_df["apply_amt"], validation_df["apply_amt"]

    # 动态特征选择
    selected_features_apply, _ = dynamic_feature_selection(
        X_train, y_train_apply, feature_cols, top_k=min(150, len(feature_cols))
    )

    X_train_selected = X_train[selected_features_apply]
    X_val_selected = X_val[selected_features_apply]

    # 集成学习训练
    apply_ensemble = EnsemblePredictor()
    apply_ensemble.fit_stacking(X_train_selected, y_train_apply, cv_folds=3)

    # 验证集预测和评估
    val_pred_apply = apply_ensemble.predict_stacking(X_val_selected)
    apply_mape = mean_absolute_percentage_error(y_val_apply, val_pred_apply)
    print(f"申购模型验证MAPE: {apply_mape:.4f}")

    # 训练赎回模型
    print("训练增强版赎回模型...")
    y_train_redeem, y_val_redeem = train_df["redeem_amt"], validation_df["redeem_amt"]

    selected_features_redeem, _ = dynamic_feature_selection(
        X_train, y_train_redeem, feature_cols, top_k=min(150, len(feature_cols))
    )

    X_train_redeem = X_train[selected_features_redeem]
    X_val_redeem = X_val[selected_features_redeem]

    redeem_ensemble = EnsemblePredictor()
    redeem_ensemble.fit_stacking(X_train_redeem, y_train_redeem, cv_folds=3)

    val_pred_redeem = redeem_ensemble.predict_stacking(X_val_redeem)
    redeem_mape = mean_absolute_percentage_error(y_val_redeem, val_pred_redeem)
    print(f"赎回模型验证MAPE: {redeem_mape:.4f}")

    return (
        apply_ensemble,
        redeem_ensemble,
        selected_features_apply,
        selected_features_redeem,
    )


def enhanced_rolling_predict(
    df_feat,
    apply_ensemble,
    redeem_ensemble,
    selected_features_apply,
    selected_features_redeem,
    days=7,
):
    """增强版滚动预测"""
    print("开始增强版7天滚动预测...")

    # 未来日期框架
    last_date = df_feat["transaction_date"].max()
    future_dates = [last_date + timedelta(days=i) for i in range(1, days + 1)]
    funds = df_feat["fund_code"].unique()

    # UV均值填充
    uv_means = (
        df_feat.groupby("fund_code")[
            ["uv_key_page_1", "uv_key_page_2", "uv_key_page_3"]
        ]
        .mean()
        .to_dict(orient="index")
    )

    # 工作数据副本
    work = df_feat.copy()
    predictions = []

    for day, predict_date in enumerate(future_dates, 1):
        print(f"预测第{day}天: {predict_date.strftime('%Y-%m-%d')}")

        # 构造当日预测样本
        day_rows = []
        for fund in funds:
            fund_hist = work[work["fund_code"] == fund].sort_values("transaction_date")
            uv_mean = uv_means.get(fund, {})

            row = {
                "fund_code": fund,
                "transaction_date": predict_date,
                "uv_key_page_1": uv_mean.get("uv_key_page_1", 0),
                "uv_key_page_2": uv_mean.get("uv_key_page_2", 0),
                "uv_key_page_3": uv_mean.get("uv_key_page_3", 0),
                "apply_amt": np.nan,
                "redeem_amt": np.nan,
                # 时间特征
                "dow": predict_date.weekday(),
                "dom": predict_date.day,
                "month": predict_date.month,
                "is_weekend": int(predict_date.weekday() >= 5),
            }
            day_rows.append(row)

        day_df = pd.DataFrame(day_rows)

        # 追加到工作数据
        work = pd.concat([work, day_df], ignore_index=True, sort=False)
        work = work.sort_values(["fund_code", "transaction_date"]).reset_index(
            drop=True
        )

        # 重新计算滞后和技术特征
        work = add_lag_roll_features(work)
        work = add_technical_indicators(work)
        work = add_volatility_features(work)
        work = add_cross_features(work)

        # 当日预测样本
        predict_today = work[work["transaction_date"] == predict_date].copy()

        # 申购预测
        if all(col in predict_today.columns for col in selected_features_apply):
            X_apply = predict_today[selected_features_apply].fillna(0)
            pred_apply = apply_ensemble.predict_stacking(X_apply)
            predict_today["apply_amt"] = np.clip(pred_apply, 0, None)

        # 赎回预测
        if all(col in predict_today.columns for col in selected_features_redeem):
            X_redeem = predict_today[selected_features_redeem].fillna(0)
            pred_redeem = redeem_ensemble.predict_stacking(X_redeem)
            predict_today["redeem_amt"] = np.clip(pred_redeem, 0, None)

        # 更新工作数据中的预测值
        work.update(predict_today[["apply_amt", "redeem_amt"]])

        # 保存预测结果
        predictions.append(
            predict_today[["fund_code", "transaction_date", "apply_amt", "redeem_amt"]]
        )

    # 合并所有预测
    final_predictions = pd.concat(predictions, ignore_index=True)
    return final_predictions.sort_values(["fund_code", "transaction_date"])


# 数据处理函数
DATA_PATH = "fund_apply_redeem_series.csv"
SUBMIT_PATH = "enhanced_submission_7days.csv"


def to_datetime_col(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["transaction_date"] = pd.to_datetime(
        df["transaction_date"].astype(str), format="%Y%m%d"
    )
    return df


def basic_cast(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    num_cols = [
        "apply_amt",
        "redeem_amt",
        "uv_key_page_1",
        "uv_key_page_2",
        "uv_key_page_3",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["fund_code"] = df["fund_code"].astype(str)
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dow"] = df["transaction_date"].dt.weekday.astype(np.int8)
    df["dom"] = df["transaction_date"].dt.day.astype(np.int8)
    df["month"] = df["transaction_date"].dt.month.astype(np.int8)
    df["is_weekend"] = (df["dow"] >= 5).astype(np.int8)
    return df


def add_lag_roll_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["fund_code", "transaction_date"]).copy()
    # 申购/赎回滞后特征
    for tgt in ["apply_amt", "redeem_amt"]:
        for lag in (1, 2, 3, 4, 5, 6, 7):
            df[f"{tgt}_lag_{lag}"] = df.groupby("fund_code")[tgt].shift(lag)
        for w in (3, 7, 14, 21):
            df[f"{tgt}_roll_mean_{w}"] = df.groupby("fund_code")[
                f"{tgt}_lag_1"
            ].transform(lambda s: s.rolling(w, min_periods=1).mean())
            df[f"{tgt}_roll_std_{w}"] = df.groupby("fund_code")[
                f"{tgt}_lag_1"
            ].transform(lambda s: s.rolling(w, min_periods=1).std())

    # UV滞后特征
    for uv in ["uv_key_page_1", "uv_key_page_2", "uv_key_page_3"]:
        for lag in (1, 2, 3, 7):
            df[f"{uv}_lag_{lag}"] = df.groupby("fund_code")[uv].shift(lag)

    return df


def encode_categorical_llm_labels(df: pd.DataFrame) -> pd.DataFrame:
    """编码LLM生成的分类特征"""
    df = df.copy()
    cat_cols = [
        "fund_type",
        "risk_level",
        "main_industry",
        "investment_style",
        "liquidity",
        "market_cap_focus",
        "market_sentiment",
        "volatility_tolerance",
        "economic_sensitivity",
        "trend_following",
        "growth_potential",
    ]

    for c in cat_cols:
        if c in df.columns:
            df[c] = (
                df[c].fillna("Unknown").astype("category").cat.codes.astype(np.int16)
            )

    return df


def main():
    """主函数：增强版基金预测流程"""
    print("=== 增强版基金申购赎回预测系统 ===")

    # 1. 数据加载和基础处理
    print("1. 加载和预处理数据...")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"缺少数据文件: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df = basic_cast(df)
    df = to_datetime_col(df)
    df = add_time_features(df)

    # 2. 生成增强LLM特征
    print("2. 生成增强版LLM特征...")
    use_fast = os.getenv("LLM_FAST", "0").strip() in ("1", "true", "True")
    cache_path = "enhanced_llm_features.pkl"

    if use_fast:
        # 快速模式：生成伪特征
        print("使用快速模式生成伪LLM特征...")
        from datetime import datetime

        rng = np.random.RandomState(42)
        features_data = []

        for fund_code in df["fund_code"].unique():
            seed = abs(hash(fund_code)) % 1000000
            local_rng = np.random.RandomState(seed)

            # 生成嵌入特征
            desc_embed = local_rng.normal(0, 1, 768).astype(np.float32)
            label_embed = local_rng.normal(0, 1, 768).astype(np.float32)

            features_data.append(
                {
                    "fund_code": fund_code,
                    **{f"desc_embed_{i}": float(desc_embed[i]) for i in range(768)},
                    **{f"label_embed_{i}": float(label_embed[i]) for i in range(768)},
                    "fund_type": ["股票型", "债券型", "混合型"][seed % 3],
                    "risk_level": ["低风险", "中风险", "高风险"][seed % 3],
                    "main_industry": ["科技", "金融", "消费", "其他"][seed % 4],
                    "investment_style": ["成长型", "价值型", "平衡型"][seed % 3],
                    "liquidity": ["高", "中", "低"][seed % 3],
                    "market_cap_focus": ["大盘", "中盘", "小盘"][seed % 3],
                    "market_sentiment": ["乐观", "中性", "谨慎"][seed % 3],
                    "volatility_tolerance": ["高", "中", "低"][seed % 3],
                    "economic_sensitivity": ["高敏感", "中敏感", "低敏感"][seed % 3],
                    "trend_following": ["强", "中", "弱"][seed % 3],
                    "defensive_score": (seed % 10) + 1,
                    "growth_potential": ["高", "中", "低"][seed % 3],
                }
            )

        features_df = pd.DataFrame(features_data)
        df = df.merge(features_df, on="fund_code", how="left")
    else:
        df = generate_enhanced_llm_features(df, cache_path=cache_path)

    # 编码分类特征
    df = encode_categorical_llm_labels(df)

    # 3. 构造增强特征
    print("3. 构造增强特征工程...")
    df = add_lag_roll_features(df)
    df = add_technical_indicators(df)
    df = add_volatility_features(df)
    df = add_cross_features(df)

    # 4. 准备训练数据
    print("4. 准备训练数据...")
    df_trainable = df.dropna().copy()

    # 5. 模型训练和验证
    print("5. 增强版模型训练...")
    max_date = df_trainable["transaction_date"].max()
    last_train_date = max_date - timedelta(days=10)
    last_validation_date = max_date - timedelta(days=7)

    (
        apply_ensemble,
        redeem_ensemble,
        selected_features_apply,
        selected_features_redeem,
    ) = enhanced_train_and_validate(df_trainable, last_train_date, last_validation_date)

    # 6. 滚动预测
    print("6. 执行7天滚动预测...")
    predictions = enhanced_rolling_predict(
        df_trainable,
        apply_ensemble,
        redeem_ensemble,
        selected_features_apply,
        selected_features_redeem,
        days=7,
    )

    # 7. 保存结果
    print("7. 保存预测结果...")
    predictions = predictions.rename(
        columns={"apply_amt": "pred_apply_amt", "redeem_amt": "pred_redeem_amt"}
    )

    predictions.to_csv(SUBMIT_PATH, index=False, encoding="utf-8-sig")
    print(f"增强版预测结果已保存至: {SUBMIT_PATH}")

    # 8. 输出特征重要性分析
    print("8. 特征重要性分析...")
    apply_importance = apply_ensemble.get_feature_importance()
    redeem_importance = redeem_ensemble.get_feature_importance()

    print("申购模型各基础模型特征重要性已计算完成")
    print("赎回模型各基础模型特征重要性已计算完成")

    print("=== 系统运行完成 ===")


if __name__ == "__main__":
    main()
