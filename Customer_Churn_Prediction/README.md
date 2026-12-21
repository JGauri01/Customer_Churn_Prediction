\# ChurnInsight – Customer Churn Prediction



\### Customer Retention Intelligence System



\*\*Developed by:\*\* Gauri Dilip Jagtap  

\*\*Domain:\*\* Data Science  

\*\*Project:\*\* Persevex Internship Project



\## 1. Project Overview



ChurnInsight is a machine learning-based customer churn prediction system designed to identify customers who are at risk of discontinuing their subscription services.



The application helps businesses understand customer behavior, identify potential retention opportunities and make informed decisions through an interactive, user-friendly dashboard.



\## 2. Project Objectives



\- Predict customers who are at risk of leaving.

\- Identify important factors associated with customer churn.

\- Compare machine learning algorithms.

\- Address class imbalance and optimize the decision threshold.

\- Explain model predictions using SHAP.

\- Provide personalized customer retention recommendations.

\- Develop an accessible application for non-technical users.



\## 3. Dataset



The project uses the IBM Telco Customer Churn dataset.



\- Original customer records: 7,043

\- Records after cleaning: 7,032

\- Input features: 19

\- Target variable: Churn

\- Problem type: Binary classification



The dataset contains customer demographics, subscription details, service usage and billing information.



\## 4. Technologies Used



| Technology | Purpose |

|---|---|

| Python | Programming |

| Pandas | Data processing |

| NumPy | Numerical operations |

| Matplotlib | Data visualization |

| Seaborn | Exploratory data analysis |

| Scikit-learn | Machine learning |

| SHAP | Model explainability |

| Joblib | Model storage |

| Streamlit | Interactive application |

| Jupyter Notebook | Model development and analysis |



\## 5. Project Methodology



1\. Dataset collection

2\. Data cleaning

3\. Exploratory data analysis

4\. Feature preprocessing

5\. Training, validation and testing

6\. Logistic Regression and Random Forest development

7\. Model comparison and evaluation

8\. Class imbalance handling

9\. Decision threshold optimization

10\. SHAP explainability

11\. Customer risk classification

12\. Retention recommendation generation

13\. Streamlit application development

14\. Application testing



\## 6. Machine Learning Models



The following algorithms were developed and compared:



\- Logistic Regression

\- Random Forest

\- Class-weighted Logistic Regression



Model evaluation was performed using accuracy, precision, recall, F1-score, ROC-AUC and confusion matrices.



Logistic Regression was selected as the final algorithm family based on validation performance. Decision threshold optimization was performed using the validation dataset.



\## 7. Application Features



\### Home



Provides an introduction, customer statistics and instructions for using the application.



\### Customer Risk Check



\- Manual customer information entry

\- Existing customer ID search

\- Sample customer assessment

\- Visual customer risk indicator

\- Personalized retention recommendations

\- Downloadable individual assessment



\### Customer Overview



\- Customer retention statistics

\- Customer loss rate

\- Contract-based churn analysis

\- Internet service-based churn analysis

\- Business insights and visualizations



\### Reports



\- Customer risk distribution

\- Risk-based customer filtering

\- Prioritized customer assessments

\- Downloadable CSV reports



\### About the Model



Provides technical information, model methodology, risk classification criteria and project limitations.



\## 8. Customer Risk Classification



Customers are classified into three categories:



| Risk Level | Suggested Action |

|---|---|

| Low Risk | Maintain customer satisfaction |

| Medium Risk | Monitor customer behavior and offer assistance |

| High Risk | Prioritize customer contact and retention efforts |



Risk categories are determined using the selected model decision threshold.



\## 9. Project Structure



```text

Customer\_Churn\_Prediction/

│

├── dashboard/

│   ├── app.py

│   └── .streamlit/

│       └── config.toml

│

├── dataset/

│   ├── WA\_Fn-UseC\_-Telco-Customer-Churn.csv

│   └── customer\_risk\_report.csv

│

├── models/

│   ├── customer\_churn\_model.pkl

│   └── threshold.pkl

│

├── notebooks/

├── screenshots/

├── requirements.txt

├── README.md

└── Project\_Report.pdf

```



\## 10. Installation and Execution



\### Install the required libraries



```bash

python -m pip install -r requirements.txt

```



\### Navigate to the dashboard folder



```bash

cd dashboard

```



\### Run the application



```bash

python -m streamlit run app.py

```



Open the following address in a web browser, or use the local URL displayed in the terminal:



```text

http://localhost:8501

```



\## 11. Business Benefits



\- Early identification of at-risk customers.

\- Improved customer retention planning.

\- Better allocation of customer support resources.

\- Data-driven business decision-making.

\- Reduced manual customer analysis.

\- Improved understanding of customer behavior.



\## 12. Project Limitations



\- The model uses historical telecom customer data.

\- Risk scores are estimates rather than guaranteed probabilities.

\- Retention recommendations are rule-based.

\- Historical associations do not establish causation.

\- Real-world deployment requires additional validation, privacy and fairness assessments.

\- The application is not connected to a live customer management system.



\## 13. Future Scope



\- Integration with customer relationship management systems.

\- Automated customer risk monitoring.

\- Periodic model retraining.

\- Additional model performance optimization.

\- Cloud-based application deployment.

\- Integration with real-time customer data.



\## 14. Conclusion



ChurnInsight demonstrates how machine learning and data analytics can support customer retention strategies.



The project combines predictive modeling, explainable artificial intelligence, business analytics and an interactive application to transform customer data into actionable insights.



\## 15. References



\- IBM Telco Customer Churn Dataset

\- Scikit-learn Documentation

\- Streamlit Documentation

\- SHAP Documentation



\## Author



\*\*Gauri Dilip Jagtap\*\*



Third-Year B.Tech Computer Engineering Student



Developed as part of the Persevex Data Science Internship Project.

