from sklearn.tree import DecisionTreeClassifier
import pandas as pd
import pickle

df=pd.read_csv('employee_attrition.csv')

X=df[['age','salary_usd','years_at_company','job_satisfaction','promotion_last_5yrs','work_accidents']]

y=df['left_company']


dtc_model=DecisionTreeClassifier(random_state=56)

dtc_model.fit(X,y)

#pred=dtc_model.predict([[35,250000,4.4,3,0,1,]])
#print(pred)

fh=open('dtc_trained_model.pkl','wb')
pickle.dump(dtc_model,fh)
fh.close()



