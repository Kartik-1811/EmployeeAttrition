import pickle

from flask import Flask,request,render_template

app=Flask(__name__)
dtc_model=pickle.load(open('dtc_trained_model.pkl','rb'))

@app.route('/',methods=['GET','POST'])
def employee_attrition():
    if request.method == 'GET':
        return render_template('employee.html')
    elif request.method == 'POST':
        age=int(request.form['age'])
        salary=int(request.form['salary'])
        years=float(request.form['years'])
        job_satisfaction=int(request.form['job_satisfaction'])
        promotion=int(request.form['promotion'])
        accidents= int(request.form['accidents'])
        print(age,salary,years,job_satisfaction,promotion,accidents)
        prediction=dtc_model.predict([[age,salary,years,job_satisfaction,promotion,accidents]])
        pred=prediction[0]
        if pred==0:
            result='The Employee Might Stay in The Company.'
        else:
            result='The Employee Might Leave the Company.'
        return render_template('prediction.html',prediction=result)

if __name__ == '__main__':
    app.run(debug=True)
