import joblib  
import pandas as pd  
from sklearn.ensemble import RandomForestClassifier  
from sklearn.preprocessing import StandardScaler  
fitur_kolom = ["age", "annual_income", "monthly_inhand_salary", "credit_history_age", "total_emi_per_month", "num_bank_accounts", "num_credit_card", "interest_rate", "num_of_loan", "delay_from_due_date", "num_of_delayed_payment", "changed_credit_limit", "num_credit_inquiries", "outstanding_debt", "credit_utilization_ratio", "amount_invested_monthly", "monthly_balance"]  
data_dummy = pd.DataFrame([[30] * len(fitur_kolom)], columns=fitur_kolom)  
X = data_dummy  
y = [2]  
scaler = StandardScaler()  
X_scaled = scaler.fit_transform(X)  
model = RandomForestClassifier()  
model.fit(X_scaled, y)  
joblib.dump(model, "credit_scoring_model.pkl")  
joblib.dump(scaler, "scaler.pkl")  
joblib.dump(fitur_kolom, "columns.pkl")  
print("Sukses!") 
