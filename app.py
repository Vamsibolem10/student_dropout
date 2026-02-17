import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
import warnings
warnings.filterwarnings('ignore')
st.set_page_config(page_title="Student Dropout Prediction", layout="wide")
st.title("Student's Dropout Prediction")
st.markdown("Using Supervised Machine Learning Classifiers")
st.header("Data Loading and Initial Exploration")
dataset_path = "student's dropout dataset.csv"
data = pd.read_csv(dataset_path)
data.rename(columns={'Nacionality': 'Nationality'}, inplace=True)
with st.expander("Dataset Information", expanded=True):
    st.subheader("Dataset Sample:")
    st.write(data.head(5).to_string())
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Rows", f"{data.shape[0]}")
    with col2:
        st.metric("Columns", f"{data.shape[1]}")
    with col3:
        st.metric("Null Values", f"{data.isnull().any().sum()}")
    st.subheader("Data Statistics:")
    st.write(data.describe().to_string())
st.header("Exploratory Data Analysis")
data_viz = data.copy()
st.write(f"**Target Classes:** {', '.join(data['Target'].unique())}")
col1, col2 = st.columns(2)
with col1:
    fig = px.pie(values=data_viz['Target'].value_counts(),
                 names=data_viz['Target'].value_counts().index.to_list())
    fig.update_traces(textposition='inside', textinfo='percent+label',
                      marker=dict(colors=['teal', 'goldenrod', 'slateblue']))
    fig.update_layout(showlegend=False, height=400, title='Distribution of Target')
    st.plotly_chart(fig, width='stretch')
with col2:
    fig = px.histogram(data_viz, x='Age at enrollment', color='Target',
                       opacity=0.75, barmode='overlay',
                       color_discrete_sequence=px.colors.qualitative.G10)
    fig.update_layout(title='Age Distribution of Students', height=400)
    st.plotly_chart(fig, width='stretch')
def get_dictionaries(category_list, dfcolumn_name, target_col, dictionary_list):
    for each_category in category_list:
        a_dictionary = dict(data_viz[data_viz[dfcolumn_name] == each_category][target_col].value_counts())
        dictionary_list.append(a_dictionary)
    return dictionary_list
def make_pie(dictionary_list, trace_list, colors_list, textposition='inside'):
    for dictionary in dictionary_list:
        trace = go.Pie(values=list(dictionary.values()), labels=list(dictionary.keys()),
                       textposition=textposition, textinfo='percent+label',
                       marker=dict(colors=colors_list))
        trace_list.append(trace)
    return trace_list
data_viz['Gender'] = data_viz['Gender'].map({1: 'Male', 0: 'Female'})
percent_count = round(data_viz['Gender'].value_counts(normalize=True) * 100, 1)
fig = px.bar(percent_count, orientation='h', text_auto=True)
fig.update_traces(marker=dict(color=['red']))
fig.update_layout(height=400, title='Gender Percentage Count of Students',
                  showlegend=False, font=dict(size=12),
                  xaxis_title='%count', yaxis_title='Gender')
st.plotly_chart(fig, width='stretch')
genders = data_viz['Gender'].unique()
genders_dictionaries = get_dictionaries(genders, 'Gender', 'Target', [])
fig = make_subplots(rows=1, cols=2, subplot_titles=['Male Students', 'Female Students'],
                    specs=[[{'type': 'pie'}, {'type': 'pie'}]])
traces = []
make_pie(genders_dictionaries, traces, ['teal', 'goldenrod', 'slateblue'])
fig.add_trace(traces[0], row=1, col=1)
fig.add_trace(traces[1], row=1, col=2)
fig.update_layout(height=500, title='Gender Distribution of Students',
                  showlegend=False, font=dict(size=12))
st.plotly_chart(fig, width='stretch')
data_viz['Course'] = data_viz['Course'].map({
    1: 'Biofuel Prod', 2: 'Animation', 3: 'Social Service',
    4: 'Agronomy', 5: 'Comm Design', 6: 'Vet Nursing',
    7: 'Informatics', 8: 'Equiniculture', 9: 'Management',
    10: 'Social Ser', 11: 'Tourism', 12: 'Nursing', 13: 'Oral Hyg',
    14: 'Advertising', 15: 'Journalism', 16: 'Basic Ed',
    17: 'Mgmt-Eve'})
percent_count = data_viz['Course'].value_counts()
fig = px.bar(percent_count, orientation='h', text_auto=True)
fig.update_traces(marker=dict(color=['red', 'orangered', 'darkorange', 'orange', 'yellow']))
fig.update_layout(height=500, title='Courses Enrolled by Students',
                  showlegend=False, font=dict(size=11),
                  xaxis_title='Total', yaxis_title='Courses')
st.plotly_chart(fig, width='stretch')
data_viz['Marital status'] = data_viz['Marital status'].map({
    1: 'Single', 2: 'Married', 3: 'Widower', 4: 'Divorced',
    5: 'Facto union', 6: 'Legally Separated'})
col1, col2 = st.columns(2)
with col1:
    count = data_viz['Marital status'].value_counts()
    fig = px.bar(count, orientation='h', text_auto=True)
    fig.update_traces(marker=dict(color=['red', 'orange']))
    fig.update_layout(height=400, title='Marital Status of Students',
                      showlegend=False, font=dict(size=11),
                      xaxis_title='Total', yaxis_title='Marital Status')
    st.plotly_chart(fig, width='stretch')
with col2:
    fig = px.histogram(data_viz, x='Marital status', color='Target',
                       text_auto='.1f', color_discrete_sequence=px.colors.qualitative.Dark2,
                       barnorm='percent', barmode='group')
    fig.update_layout(title='Marital Status by Target', yaxis_title='%count', height=400)
    st.plotly_chart(fig, width='stretch')
to_convert = ['Debtor', 'Tuition fees up to date', 'Scholarship holder']
for i in to_convert:
    data_viz[i] = data_viz[i].map({1: 'Yes', 0: 'No'})
debt = data_viz['Debtor'].unique()
debt_dictionaries = get_dictionaries(debt, 'Debtor', 'Target', [])
tuition = data_viz['Tuition fees up to date'].unique()
tuition_dictionaries = get_dictionaries(tuition, 'Tuition fees up to date', 'Target', [])
scholarship = data_viz['Scholarship holder'].unique()
scholarship_dictionaries = get_dictionaries(scholarship, 'Scholarship holder', 'Target', [])
fig = make_subplots(rows=3, cols=2,
                    subplot_titles=['No Debt', 'Debt', 'Tuition Paid', 'Tuition Not Paid', 'No Scholarship', 'Scholarship'],
                    specs=[[{'type': 'pie'}, {'type': 'pie'}],
                           [{'type': 'pie'}, {'type': 'pie'}],
                           [{'type': 'pie'}, {'type': 'pie'}]],
                    vertical_spacing=0.12)
traces = []
make_pie(debt_dictionaries, traces, ['teal', 'goldenrod', 'slateblue'])
make_pie(tuition_dictionaries, traces, ['teal', 'goldenrod', 'slateblue'])
make_pie(scholarship_dictionaries, traces, ['teal', 'goldenrod', 'slateblue'])
fig.add_trace(traces[0], row=1, col=1)
fig.add_trace(traces[1], row=1, col=2)
fig.add_trace(traces[2], row=2, col=1)
fig.add_trace(traces[3], row=2, col=2)
fig.add_trace(traces[4], row=3, col=1)
fig.add_trace(traces[5], row=3, col=2)
fig.update_layout(title="Students Financial Status", height=1000, showlegend=False)
st.plotly_chart(fig, width='stretch')
st.header("Data Preparation")
st.subheader("Feature Correlation (Before Processing)")
fig = px.imshow(data.drop('Target', axis=1).corr().round(2), text_auto=True, 
                 aspect="auto", color_continuous_scale='RdBu_r')
fig.update_layout(title='Correlation Analysis for Independent Features', height=600)
st.plotly_chart(fig, width='stretch')
data_forPCA = data[['Curricular units 1st sem (credited)',
                     'Curricular units 1st sem (enrolled)',
                     'Curricular units 1st sem (evaluations)',
                     'Curricular units 1st sem (without evaluations)',
                     'Curricular units 1st sem (approved)',
                     'Curricular units 1st sem (grade)',
                     'Curricular units 2nd sem (credited)',
                     'Curricular units 2nd sem (enrolled)',
                     'Curricular units 2nd sem (evaluations)',
                     'Curricular units 2nd sem (without evaluations)',
                     'Curricular units 2nd sem (approved)',
                     'Curricular units 2nd sem (grade)']]
pca = PCA(n_components=1)
pca_result = pca.fit_transform(data_forPCA)
df_pca = pd.DataFrame(data=pca_result, columns=['PCA Feature']).squeeze()
data['Curricular 1st and 2nd sem PCA'] = df_pca
data.drop(['Nationality', 'Mother\'s occupation', 'Father\'s qualification',
           'Curricular units 1st sem (credited)',
           'Curricular units 1st sem (enrolled)',
           'Curricular units 1st sem (evaluations)',
           'Curricular units 1st sem (without evaluations)',
           'Curricular units 1st sem (approved)',
           'Curricular units 1st sem (grade)',
           'Curricular units 2nd sem (credited)',
           'Curricular units 2nd sem (enrolled)',
           'Curricular units 2nd sem (evaluations)',
           'Curricular units 2nd sem (without evaluations)',
           'Curricular units 2nd sem (approved)',
           'Curricular units 2nd sem (grade)', 'Inflation rate', 'GDP',
           'Unemployment rate'], axis=1, inplace=True)
st.subheader("Feature Correlation (After Processing)")
fig = px.imshow(data.drop('Target', axis=1).corr().round(2), text_auto=True,
                 aspect="auto", color_continuous_scale='RdBu_r')
fig.update_layout(title='Correlation Analysis (Feature Reduced)', height=600)
st.plotly_chart(fig, width='stretch')
dummies = pd.get_dummies(data['Target'])
# Keep only the 'Dropout' column as the binary target (fallback to the last column)
if 'Dropout' in dummies.columns:
    data['Target'] = dummies['Dropout']
else:
    data['Target'] = dummies.iloc[:, -1]
# Ensure `y` is a 1-D numpy array of labels
y = np.ravel(np.array(data['Target']))
X_features = data.drop('Target', axis=1)
scaler = StandardScaler()
X = scaler.fit_transform(X_features)
st.success("Data preparation completed!")
st.header("Model Building and Training")
st.info("Training 5 different machine learning models...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
target_value, frequency = np.unique(y, return_counts=True)
max_val = frequency.max()
baseline_acc = round((max_val / len(y)) * 100, 3)
st.metric("Baseline Accuracy to Beat", f"{baseline_acc}%")
trained_models = []
model_accuracies = {}
status = st.empty()
status.info("Training Logistic Regression...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train, y_train)
y_pred = lr_model.predict(X_test)
lr_acc = round(accuracy_score(y_test, y_pred), 2)
st.write(f"Logistic Regression - Test Accuracy: **{lr_acc * 100}%**")
trained_models.append(lr_model)
model_accuracies['Logistic Regression'] = lr_acc
status.info("Training Decision Tree...")
depth_values = list(range(1, 21))
training_acc, validation_acc = [], []
for d in depth_values:
    tree_model = DecisionTreeClassifier(max_depth=d, random_state=42)
    tree_model.fit(X_train, y_train)
    training_acc.append(accuracy_score(y_train, tree_model.predict(X_train)))
    validation_acc.append(accuracy_score(y_val, tree_model.predict(X_val)))
fig_dt = plt.figure(figsize=(10, 5))
plt.plot(training_acc, label='Training Accuracy', linewidth=2)
plt.plot(validation_acc, label='Validation Accuracy', linewidth=2)
plt.xlabel('Depth Values')
plt.ylabel('Accuracy Score')
plt.title('Decision Tree Learning Curve')
plt.legend()
st.pyplot(fig_dt, width='stretch')
plt.close()
best_depth = validation_acc.index(max(validation_acc)) + 1
tree_model = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
tree_model.fit(X_train, y_train)
y_pred = tree_model.predict(X_test)
tree_acc = round(accuracy_score(y_test, y_pred), 2)
st.write(f"Decision Tree (Depth={best_depth}) - Test Accuracy: **{tree_acc * 100}%**")
trained_models.append(tree_model)
model_accuracies['Decision Tree'] = tree_acc
status.info("Training SVM...")
kernels = ['linear', 'poly', 'rbf', 'sigmoid']
score_list, svm_linear = {}, []
for k in kernels:
    svm_model = SVC(random_state=42, kernel=k)
    svm_model.fit(X_train, y_train)
    if k == 'linear':
        svm_linear.append(svm_model)
    score_list[k] = svm_model.score(X_val, y_val)
best_kernel = max(score_list, key=score_list.get)
svm_model = SVC(random_state=42, kernel=best_kernel)
svm_model.fit(X_train, y_train)
y_pred = svm_model.predict(X_test)
svm_acc = round(accuracy_score(y_test, y_pred), 2)
st.write(f"SVM (Kernel={best_kernel}) - Test Accuracy: **{svm_acc * 100}%**")
trained_models.append(svm_model)
model_accuracies['SVM'] = svm_acc
status.info("Training Random Forest...")
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
param_grid = {
    'n_estimators': [25, 50, 75, 100],
    'max_features': ['sqrt', 'log2', None],
    'max_depth': [3, 6, 9],
    'max_leaf_nodes': [3, 6, 9],
}
grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5)
grid_search.fit(X_train, y_train)
best_rf_parameters = grid_search.best_params_
grid_rf_model = RandomForestClassifier(random_state=42, **best_rf_parameters)
grid_rf_model.fit(X_train, y_train)
y_pred = grid_rf_model.predict(X_test)
rf_acc = round(accuracy_score(y_test, y_pred), 2)
st.write(f"Random Forest - Test Accuracy: **{rf_acc * 100}%**")
trained_models.append(grid_rf_model)
model_accuracies['Random Forest'] = rf_acc
status.info("Training KNN...")
param_grid = {'n_neighbors': np.arange(1, 25)}
grid_knn = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5)
grid_knn.fit(X_train, y_train)
train_accuracy, val_accuracy = [], []
for i in range(1, 21):
    knn_model = KNeighborsClassifier(n_neighbors=i)
    knn_model.fit(X_train, y_train)
    train_accuracy.append(accuracy_score(y_train, knn_model.predict(X_train)))
    val_accuracy.append(accuracy_score(y_val, knn_model.predict(X_val)))
fig_knn = plt.figure(figsize=(10, 5))
plt.plot(train_accuracy, label='Training Accuracy', linewidth=2)
plt.plot(val_accuracy, label='Validation Accuracy', linewidth=2)
plt.xlabel('n Values')
plt.ylabel('Accuracy Score')
plt.title('KNN Learning Curve')
plt.legend()
st.pyplot(fig_knn, width='stretch')
plt.close()
best_n = val_accuracy.index(max(val_accuracy)) + 1
knn_model = KNeighborsClassifier(n_neighbors=best_n)
knn_model.fit(X_train, y_train)
y_pred = knn_model.predict(X_test)
knn_acc = round(accuracy_score(y_test, y_pred), 2)
st.write(f"KNN (n_neighbors={best_n}) - Test Accuracy: **{knn_acc * 100}%**")
trained_models.append(knn_model)
model_accuracies['KNN'] = knn_acc
status.empty()
st.header("Model Performance Comparison")
st.subheader("All Models Test Accuracy Comparison:")
accuracy_df = pd.DataFrame({
    'Model': list(model_accuracies.keys()),
    'Test Accuracy (%)': [f"{acc*100:.2f}%" for acc in model_accuracies.values()],
    'Accuracy Score': list(model_accuracies.values())
})
col1, col2 = st.columns([2, 1])
with col1:
    st.dataframe(accuracy_df[['Model', 'Test Accuracy (%)']], width='stretch')
with col2:
    st.metric("Best Model Score", f"{max(model_accuracies.values())*100:.2f}%")
fig = px.bar(
    x=list(model_accuracies.keys()),
    y=list(model_accuracies.values()),
    color=list(model_accuracies.values()),
    color_continuous_scale='Viridis',
    labels={'x': 'Classifier', 'y': 'Accuracy'},
    text=[f"{acc*100:.2f}%" for acc in model_accuracies.values()],
    title='Test Accuracy Performance of All 5 Classification Models',
    height=500
)
fig.update_traces(textposition='outside', textfont=dict(size=14, color='black'))
fig.update_layout(
    showlegend=False,
    xaxis_title='Machine Learning Model',
    yaxis_title='Test Accuracy',
    yaxis=dict(range=[0, 1]),
    font=dict(size=12)
)
st.plotly_chart(fig, width='stretch')
st.subheader("Model Ranking by Test Accuracy:")
sorted_models = sorted(model_accuracies.items(), key=lambda x: x[1], reverse=True)
for rank, (model_name, accuracy) in enumerate(sorted_models, 1):
    col1, col2, col3 = st.columns([1, 3, 1])
    with col1:
        st.metric(f"#{rank}", model_name)
    with col2:
        st.progress(accuracy)
    with col3:
        st.metric("Accuracy", f"{accuracy*100:.2f}%")
st.header("Confusion Matrices")
list_of_models = ['Logistic Regression', 'Decision Tree', 'SVM', 'Random Forest', 'KNN']
dictionary_models = {list_of_models[i]: trained_models[i] for i in range(len(list_of_models))}
best_score = max(model_accuracies.values())
key_best_model = [k for k, v in model_accuracies.items() if v == best_score][0]
best_model = dictionary_models[key_best_model]
st.subheader(f"Best Model Confusion Matrix: {key_best_model}")
# Use explicit confusion matrix and Plotly heatmap for reliable rendering in Streamlit
cm = confusion_matrix(y_test, best_model.predict(X_test))
labels_cm = ['Not Dropout', 'Dropout']
fig_cm = px.imshow(cm, labels=dict(x="Predicted", y="Actual", color="Count"),
                   x=labels_cm, y=labels_cm, color_continuous_scale='Blues', text_auto=True,
                   title=f"{key_best_model} - Best Model")
st.plotly_chart(fig_cm, width='stretch')
dictionary_models.pop(key_best_model)
st.subheader("Other Models Confusion Matrices")
labels_cm = ['Not Dropout', 'Dropout']
fig = make_subplots(rows=2, cols=2, subplot_titles=list(dictionary_models.keys()))
for idx, (key, value) in enumerate(dictionary_models.items()):
    r = idx // 2 + 1
    c = idx % 2 + 1
    cm = confusion_matrix(y_test, value.predict(X_test))
    heat = go.Heatmap(z=cm, x=labels_cm, y=labels_cm, colorscale='Viridis', showscale=False)
    fig.add_trace(heat, row=r, col=c)
    fig.update_xaxes(title_text='Predicted', row=r, col=c)
    fig.update_yaxes(title_text='Actual', row=r, col=c)
fig.update_layout(height=800, title_text='Other Models Confusion Matrices')
st.plotly_chart(fig, width='stretch')
st.header("Feature Importances")
feature = X_features.columns
lr_importance = pd.Series(np.exp(lr_model.coef_[0]), index=feature).sort_values()
dt_importance = pd.Series(np.exp(tree_model.feature_importances_), index=feature).sort_values()
rf_importance = pd.Series(np.exp(grid_rf_model.feature_importances_), index=feature).sort_values()
svm_importance = pd.Series(np.exp(svm_linear[0].coef_[0]), index=feature).sort_values()
fig, ax = plt.subplots(2, 2, figsize=(14, 10))
lr_importance.plot(kind='barh', ax=ax[0][0], title='Logistic Regression', color='skyblue')
dt_importance.plot(kind='barh', ax=ax[0][1], title='Decision Tree', color='lightcoral')
rf_importance.plot(kind='barh', ax=ax[1][0], title='Random Forest', color='lightgreen')
svm_importance.plot(kind='barh', ax=ax[1][1], title='SVM', color='lightyellow')
for axes_row in ax:
    for axes in axes_row:
        axes.axvline(x=1, color='black')
plt.tight_layout()
st.pyplot(fig, width='stretch')
plt.close()
st.header("ROC Curve Analysis")
y_pred = best_model.predict(X_test)
fpr, tpr, threshold = roc_curve(y_test, y_pred)
roc_auc = auc(fpr, tpr)
fig_roc = plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {round(roc_auc, 2)})', linewidth=2)
plt.plot([0, 1], [0, 1], 'r--', label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'ROC Curve - {key_best_model}')
plt.legend(loc="lower right")
st.pyplot(fig_roc, width='stretch')
plt.close()
st.metric("AUC Score", f"{round(roc_auc, 2)}")
st.header("PROJECT EXECUTION COMPLETED SUCCESSFULLY!")
st.balloons()
summary_col1, summary_col2, summary_col3 = st.columns(3)
with summary_col1:
    st.metric("Best Model", key_best_model)
with summary_col2:
    st.metric("Best Accuracy", f"{round(best_score * 100, 2)}%")
with summary_col3:
    st.metric("AUC Score", f"{round(roc_auc, 2)}")

st.markdown("""
---
###Summary

This student dropout prediction project demonstrates a complete machine learning pipeline:

- **Data Exploration**: Analyzed student demographics, financial status, and performance metrics
- **Feature Engineering**: Applied PCA for dimensionality reduction and feature scaling
- **Model Training**: Implemented 5 different classification algorithms with hyperparameter tuning
- **Model Evaluation**: Compared performance using confusion matrices, accuracy scores, and ROC curves

""")