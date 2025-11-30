import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2,t

#I extracted zip mannualy to have directly the excel. I know we could have done as in lab 3  
print("===========\n---TASK1---\n===========")
#Load dataset
data = pd.read_excel("Folds5x2_pp.xlsx")
print("First rows of the dataset:\n", data.head())
print("Original dataset shape (rows, columns):", data.shape)

#Check for missing / malformed data
missing = data.isnull().sum()# count how many NaN in each column(just precausion)
print("\n--- Missing values per column ---")
print(missing)

# Remove rows with any missing values (if there's any)
rows_before = data.shape[0]
data = data.dropna()
rows_after = data.shape[0]
print("\nRows before removing missing values:", rows_before)
print("Rows after removing missing values :", rows_after)

#Outlier detection and removal using z-score |z| > 3 <=> detect values that have 0.3% or less  of probalities to happen 
#We only use the numeric columns in the dataset
numeric_cols = ["AT", "V", "AP", "RH", "PE"]

#Compute mean and std for each numeric column
means = {}
stds = {}
for col in numeric_cols:
    means[col] = data[col].mean()
    stds[col] = data[col].std()   # pandas std uses ddof=1 by default

# Build a mask that says which rows are outliers
outlier = []
for i in range(len(data)):
    is_outlier = False
    for col in numeric_cols:
        z_value = (data[col].iloc[i] - means[col]) / stds[col]
        if abs(z_value) > 3: # if this value is more than 3 std away from mean
            is_outlier = True
            break # we can stop checking other columns for this row
    outlier.append(is_outlier)

outlier=np.array(outlier)
print (outlier)
n_outliers=outlier.sum()
print("\nNumber of detected outlier rows:", n_outliers)

#Remove outliers from the dataset
data = data.loc[outlier==False].reset_index(drop=True) 
print("Dataset shape after removing outliers:", data.shape)

#Descriptive statistics on cleaned data as we did in the labs 
print("\n--- Descriptive statistics for cleaned data ---")
print(data[numeric_cols].describe())

#Distributions of energy output and features
#Extract target variable (Energy Output) for later tasks
EP = data["PE"]

plt.figure(figsize=(3,1))
plt.hist(EP, bins=40, edgecolor='black', alpha=0.7)
plt.title("Distribution of Energy Output (EP)")
plt.xlabel("Energy Output (MW)")
plt.ylabel("Frequency")
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

#Plot distributions of the input features
for col in ["AT", "V", "AP", "RH"]:
    plt.figure(figsize=(7, 5))
    plt.hist(data[col], bins=40, edgecolor='black', alpha=0.7)
    plt.title("Distribution of " + col)
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.show()

print("===========\n---TASK2---\n===========")
# Hypothesis Testing
# Hypothesis on the mean:
# H0: mu = 450   vs   H1: mu ≠ 450
mu_0 = 450  # assumed population mean
n = len(EP)
sample_mean = np.mean(EP)
sample_std = np.std(EP, ddof=1)

t_stat = (sample_mean-mu_0)/(sample_std / np.sqrt(n))

print("--- Hypothesis Test on Mean ---")
print(f"Sample mean = {sample_mean:.3f}")
print(f"Sample std = {sample_std:.3f}")
print(f"t-statistic = {t_stat:.3f}")

#Critical value for two-tailed test (95% confidence, large n, Z=1.96(alpha =0.05))
alpha = 0.05
z_crit = 1.96 #we could use ppf function to deduce any z in fonction of alpha

if abs(t_stat) > z_crit:
    print(f" |t_stat|>z_crit => Reject H0: The mean energy output is significantly different from {mu_0} MW.")
else:
    print(f"|t_stat|<z_crit =>Fail to reject H0: No significant evidence that the mean differs from {mu_0} MW.")

#Hypothesis Test on Variance
#H0: sigma^2 = 200  vs  H1: sigma^2 ≠ 200
sigma0_sq = 200
sample_var = np.var(EP,ddof=1)

chi2_stat = (n-1)*sample_var/sigma0_sq

print("--- Hypothesis Test on Variance ---")
print(f"Sample variance = {sample_var:.3f}")
print(f"Chi-square statistic = {chi2_stat:.3f}")

#Approx critical bounds for 95% confidence
chi2_lower = chi2.ppf(alpha/2, n-1)
chi2_upper = chi2.ppf(1 - alpha/2, n-1)

if chi2_stat < chi2_lower or chi2_stat > chi2_upper:
    print(f"|chi2_stat|>chi2_upper => Reject H0: The variance is significantly different from {sigma0_sq}")
else:
    print(f"|chi2_stat<chi2_upper =>Fail to reject H0: No significant difference from variance ={sigma0_sq}")

print("---Summary---")
print(f"Mean of EP: {sample_mean:.3f}")
print(f"Variance of EP: {sample_var:.3f}")




print("===========\n---TASK3---\n===========")
X = data[["AT", "V", "AP", "RH"]].values #we implement .values for matrix calculation 
Y = data["PE"].values
#Train/test split (as Lab 3 but 80/20)
sample_number = X.shape[0]
train_time = int(sample_number*0.8)
test_time = sample_number-train_time

print("The sizes of the training and testing sets are:", train_time, "and", test_time, "respectively")#just curiosity, and to see that all is in order, as in lab 2 
 
X_train = X[:train_time, :]
X_test = X[train_time:, :]
Y_train = Y[:train_time]
Y_test = Y[train_time:]

print("Shapes of training sets: X_train =", X_train.shape, ", Y_train =", Y_train.shape)
print("Shapes of testing sets:  X_test  =", X_test.shape, ", Y_test  =", Y_test.shape)

# Add bias term (column of ones)
X_train_bias = np.c_[np.ones(X_train.shape[0]), X_train]
X_test_bias = np.c_[np.ones(X_test.shape[0]),  X_test]

# teta = (X^T)^(-1) X^T Y (using only training data, like that we will use and apply it later to the test data) 
XtX = X_train_bias.T@X_train_bias
XtX_inv = np.linalg.inv(XtX)
Xty = X_train_bias.T@ Y_train
theta = XtX_inv@Xty

print("\n--- Linear Regression Coefficients (train) ---")
feature_names = ["Bias", "AT", "V", "AP", "RH"]
for i in range(len(feature_names)):
    print(f"{feature_names[i]}:{theta[i]:.4f}")

#Predictions on train and test sets
Y_pred_train = X_train_bias@theta
Y_pred_test = X_test_bias@theta

#Performance metrics (MSE + R^2)-especially on test set
mse_train = np.mean((Y_train-Y_pred_train)**2)
mse_test = np.mean((Y_test-Y_pred_test)**2)

r2_train = 1-np.sum((Y_train-Y_pred_train)**2)/np.sum((Y_train-np.mean(Y_train))** 2)
r2_test = 1-np.sum((Y_test-Y_pred_test)**2)/np.sum((Y_test-np.mean(Y_test))** 2)

print("--- Model Performance ---")
print(f"Train MSE: {mse_train:.3f}")
print(f"Test  MSE: {mse_test:.3f}")
print(f"Train R^2: {r2_train:.3f}")
print(f"Test  R^2: {r2_test:.3f}")

#Now we are computing the p-values (we remeber that fo regression models H0: teta_i=0, as PE=teta0+teta1AT+teta2V+beta3AD+teta4RH+error)
residuals_train = Y_train-Y_pred_train

sse = np.sum(residuals_train**2)
n_train = X_train_bias.shape[0]
p_params = X_train_bias.shape[1]
sigma2_hat = sse/(n_train-p_params)
var_theta = sigma2_hat*XtX_inv #covariance matrix of theta: Var(theta_hat) = sigma^2_hat * (X^T X)^(-1)
se_theta = np.sqrt(np.diag(var_theta))#standard errors of each coefficient = sqrt of diagonal of Var(theta_hat)

t_stats = theta / se_theta#t-test computing for each coefficient
df = n_train - p_params
p_values = 2*(1-t.cdf(np.abs(t_stats), df=df))#Using 2 two-tailed

for name, tval, pval in zip(feature_names, t_stats, p_values):
    if pval<0.05:
        print(f"{name}:t={tval:.3f}, p-value={pval:.6f} => We reject H0:{name}=0")
    else:
        print(f"{name}:t={tval:.3f}, p-value={pval:.6f} => We fail reject H0:{name}=0")

#We plot our solution to see the results. What we'll do is plot teh predicted with teta and then compare it in funcion of our x axis teh real outcome, if the blue point is intersecting with teh red line the model predicted it perfectly 
plt.figure(figsize=(7, 7))
plt.scatter(Y_test, Y_pred_test, alpha=0.6, edgecolors='k')
plt.plot([Y_test.min(), Y_test.max()],[Y_test.min(), Y_test.max()],'r--', lw=2)
plt.xlabel("Actual Energy Output (PE) - Test")
plt.ylabel("Predicted Energy Output (PE) - Test")
plt.title("Linear Regression: Predicted vs Actual (Test set)")
plt.grid()
plt.show()

#Residual analysis for the linear model
#We already have residuals_train from the p-value computation
residuals_test = Y_test - Y_pred_test

plt.figure(figsize=(7, 7))
plt.scatter(Y_pred_train, residuals_train, alpha = 0.5, edgecolors = 'k', label = "Train")
plt.scatter(Y_pred_test, residuals_test,  alpha = 0.5, edgecolors = 'r', label = "Test")
plt.axhline(0, color = 'gray', linestyle = '--', linewidth = 2)
plt.xlabel("Predicted Energy Output (PE)")
plt.ylabel("Residuals (Actual - Predicted)")
plt.title("Residuals vs Predicted values - Linear model")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize = (7, 7))
plt.hist(residuals_test, bins = 40, edgecolor = 'black', alpha = 0.7)
plt.xlabel("Residuals on test set")
plt.ylabel("Frequency")
plt.title("Distribution of residuals - Linear model (test set)")
plt.show()


#NOW WE ARE MAKING THE EXPANDED 
print("===========\n---TASK3 - Implementing expanded features on regression---\n===========")

n_features_expanded = 15
X_expanded = np.zeros((sample_number, n_features_expanded))

# Column 0: bias term
X_expanded[:,0]=1.0

# Columns 1-4: original features AT, V, AP, RH
X_expanded[:,1]=X[:,0]
X_expanded[:,2]=X[:,1]
X_expanded[:,3]=X[:,2]
X_expanded[:,4]=X[:,3]

# Columns 5-8: squared terms AT^2, V^2, AP^2, RH^2
X_expanded[:,5]=X[:,0]**2
X_expanded[:,6]=X[:,1]**2
X_expanded[:,7]=X[:,2]**2
X_expanded[:,8]=X[:,3]**2

# Columns 9-14: interaction terms AT*V, AT*AP, AT*RH, V*AP, V*RH, AP*RH
X_expanded[:,9]=X[:,0]*X[:,1]
X_expanded[:,10]=X[:,0]*X[:,2]
X_expanded[:,11]=X[:,0]*X[:,3]
X_expanded[:,12]=X[:,1]*X[:,2]
X_expanded[:,13]=X[:,1]*X[:,3]
X_expanded[:,14]=X[:,2]*X[:,3]

feature_names_expanded = ["Bias","AT", "V", "AP", "RH","AT^2", "V^2", "AP^2", "RH^2","AT*V", "AT*AP", "AT*RH","V*AP", "V*RH","AP*RH"]

# Train/test split for the expanded features, using the same indices as before
X_train_expanded = X_expanded[:train_time, :]
X_test_expanded  = X_expanded[train_time:, :]

print("Shapes of expanded training set:", X_train_expanded.shape)
print("Shapes of expanded testing set:",  X_test_expanded.shape)
# Normal Equation with the expanded features (same idea as in the lab)
XtX_exp = X_train_expanded.T @ X_train_expanded
XtX_exp_inv = np.linalg.inv(XtX_exp)
Xty_exp = X_train_expanded.T @ Y_train
theta_expanded = XtX_exp_inv @ Xty_exp

print("\n---Higher order model coefficients (train)---")
i = 0
while i < len(feature_names_expanded):
    print(f"{feature_names_expanded[i]}: {theta_expanded[i]:.4f}")
    i = i + 1

# Predictions with the higher order model
Y_pred_train_exp = X_train_expanded @ theta_expanded
Y_pred_test_exp  = X_test_expanded @ theta_expanded

#Performance (MSE + R^2) for the higher order model
mse_train_exp = np.mean((Y_train - Y_pred_train_exp) ** 2)
mse_test_exp  = np.mean((Y_test  - Y_pred_test_exp)  ** 2)

r2_train_exp = 1 - np.sum((Y_train - Y_pred_train_exp) ** 2) / np.sum((Y_train - np.mean(Y_train)) ** 2)
r2_test_exp  = 1 - np.sum((Y_test  - Y_pred_test_exp)  ** 2) / np.sum((Y_test  - np.mean(Y_test)) ** 2)

print("\n---Higher order model performance---")
print(f"Train MSE (expanded): {mse_train_exp:.3f}")
print(f"Test MSE (expanded): {mse_test_exp:.3f}")
print(f"Train R^2 (expanded): {r2_train_exp:.3f}")
print(f"Test R^2 (expanded): {r2_test_exp:.3f}")
print("\n--- Comparison of model accuracy on test data ---")
print(f"Linear model Test R^2 = {r2_test:.3f}")
print(f"Higher order model Test R^2 = {r2_test_exp:.3f}")

#Plot predicted vs actual for the higher order model
plt.figure(figsize=(7, 7))
plt.scatter(Y_test, Y_pred_test_exp, alpha = 0.6, edgecolors = 'k')
plt.plot([Y_test.min(), Y_test.max()], [Y_test.min(), Y_test.max()], 'r--', lw = 2)
plt.xlabel("Actual Energy Output (PE) - Test")
plt.ylabel("Predicted Energy Output (PE) - Test (higher order)")
plt.title("Higher order regression: Predicted vs Actual (Test set)")
plt.grid(True, linestyle = '--', alpha = 0.5)
plt.show()

#Residual analysis for the higher order model
#We compute residuals on train and test as(actual-predicted)
residuals_train_exp = Y_train - Y_pred_train_exp
residuals_test_exp  = Y_test  - Y_pred_test_exp

plt.figure(figsize = (7,7))
plt.scatter(Y_pred_train_exp,residuals_train_exp, alpha = 0.5,edgecolors = 'k',label = "Train")
plt.scatter(Y_pred_test_exp,residuals_test_exp, alpha = 0.5,edgecolors = 'r',label = "Test")
plt.axhline(0,color = 'gray',linestyle = '--',linewidth = 2)
plt.xlabel("Predicted Energy Output (PE) - higher order model")
plt.ylabel("Residuals (Actual - Predicted)")
plt.title("Residuals vs Predicted values - Higher order model")
plt.legend()
plt.show()

plt.figure(figsize = (7,7))
plt.hist(residuals_test_exp,bins = 40,edgecolor = 'black',alpha = 0.7)
plt.xlabel("Residuals on test set (higher order model)")
plt.ylabel("Frequency")
plt.title("Distribution of residuals - Higher order model (test set)")
plt.grid(True,linestyle = '--',alpha = 0.5)
plt.show()




print("===========\n---TASK4---\n===========")

#binary conversion of the target(EP)as in lab2 (classification part)
threshold_EP=sample_mean
Y_binary=(Y>threshold_EP).astype(int)

#Split binary labels with their respectives %
Y_train_bin=Y_binary[:train_time]
Y_test_bin=Y_binary[train_time:]

def sigmoid(z):
    return 1.0/(1.0+np.exp(-z))#the traditional way

def predict_proba_log(X_input,beta):
    return sigmoid(X_input@beta)

def predict_labels_log(X_input,beta):
    #Convert probabilities to 0/1 using threshold 0.5
    probs=predict_proba_log(X_input,beta)
    y_hat_bin=(probs>=0.5).astype(int)
    return y_hat_bin

def accuracy_score_simple(y_true,y_pred):
    #Simple accuracy:correct predictions/total
    return np.mean(y_true==y_pred)

def logistic_gradient_descent(X_input,y_input,alpha,max_iter,tol):
    #Logistic regression training using gradient descent
    #We stop when gradient norm is smaller than tol
    n_train_local=X_input.shape[0]
    n_features=X_input.shape[1]
    beta=np.zeros(n_features)   #start from zeros

    for it in range(max_iter):
        z=X_input@beta#Current prediction
        y_hat=sigmoid(z)
        gradient=(X_input.T@(y_input-y_hat))/n_train_local#Gradient of log-likelihood (session 5)
        beta=beta+alpha*gradient#Update step
        grad_norm=np.linalg.norm(gradient)#Check convergence
        if grad_norm<tol:
            return beta,it+1
    return beta,max_iter #if not converged in max_iter,return last beta and max_iter

learning_rates=[0.0001,0.001,0.01]#We try different learning rates as asked 
max_iter=5000
tol=1e-6
for alpha_lr in learning_rates:
    print("\n---Logistic regression with learning rate alpha=",alpha_lr,"---")
    beta_log,n_iterations=logistic_gradient_descent(X_train_bias,Y_train_bin,alpha_lr,max_iter,tol)#Train logistic model on TRAIN data
    #Predictions on train and test sets
    Y_pred_train_bin=predict_labels_log(X_train_bias,beta_log)
    Y_pred_test_bin=predict_labels_log(X_test_bias,beta_log)
    #Accuracy on train and test
    acc_train=accuracy_score_simple(Y_train_bin,Y_pred_train_bin)
    acc_test=accuracy_score_simple(Y_test_bin,Y_pred_test_bin)
    print("Iterations until convergence:",n_iterations)
    print(f"Training accuracy:{acc_train*100:.3f}%")
    print(f"Testing accuracy:{acc_test*100:.3f}%")
    
    
    
    
    
    
print("===========\n---TASK5---\n===========")


from tensorflow.keras.layers import Dense,Input
from tensorflow.keras import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import tensorflow as tf
from sklearn.metrics import mean_squared_error

print(tf.config.list_physical_devices('GPU'))

#Defining the number of neurons in each layer (input, hidden layer, output):
number_neurons=15
input_size=X_train.shape[1]
output_size=1

#Defining the neural network (regression)
inp=Input(shape=(input_size,))
x=Dense(number_neurons,activation='linear')(inp)
out=Dense(output_size,activation=None)(x)

model=Model(inp,out)
optimizer=Adam(learning_rate=1e-3)
model.compile(optimizer,loss='mean_squared_error')

#Early stopping like in Lab 3
es=EarlyStopping(monitor='val_loss',patience=16,restore_best_weights=True)

#Training the model
history=model.fit(X_train,Y_train,epochs=1000,batch_size=64,validation_data=(X_test,Y_test), callbacks=[es])

#Plot training and validation loss
print(history.history.keys())
validation_Loss=history.history['val_loss']
Losses=history.history['loss']

plt.figure()
plt.plot(validation_Loss[0:])
plt.plot(Losses[0:])
plt.yscale('log')
plt.xlabel("epoch")
plt.ylabel("loss")
plt.grid()
plt.legend(['validation loss','loss'])
plt.title("Regression NN training/validation loss")
plt.show()

print("Epochs run:",len(history.history["loss"]))

#Predictions on test set with the neural network
Y_pred_test_nn=model.predict(X_test).flatten()

#Compute MSE on test set
mse_nn=mean_squared_error(Y_test,Y_pred_test_nn)
print(f"Neural network Test MSE:{mse_nn:.3f}")

#Compute R^2 on test set (same formula as before)
ss_res=np.sum((Y_test-Y_pred_test_nn)**2)
ss_tot=np.sum((Y_test-np.mean(Y_test))**2)
r2_nn=1-ss_res/ss_tot
print(f"Neural network Test R^2:{r2_nn:.3f}")



#Now we pass to the classification part 
print("---Classification section---")

number_neurons_clf=15

inp_clf=Input(shape=(input_size,))
x_clf=Dense(number_neurons_clf,activation='relu')(inp_clf)
out_clf=Dense(1,activation='sigmoid')(x_clf) #probability of class 1

model_clf=Model(inp_clf,out_clf)
optimizer_clf=Adam(learning_rate=1e-3)
model_clf.compile(optimizer=optimizer_clf,loss='binary_crossentropy',metrics=['accuracy'])

es_clf=EarlyStopping(monitor='val_loss',patience=16,restore_best_weights=True)

history_clf=model_clf.fit(X_train,Y_train_bin, epochs=1000, batch_size=64, validation_data=(X_test,Y_test_bin),callbacks=[es_clf])

print("Epochs run (classification NN):",len(history_clf.history["loss"]))

#Accuracy on train and test for the classifier
train_loss_clf,train_acc_clf=model_clf.evaluate(X_train,Y_train_bin,verbose=0)
test_loss_clf,test_acc_clf=model_clf.evaluate(X_test,Y_test_bin,verbose=0)

print(f"Train accuracy (NN classifier):{train_acc_clf:.3f}")
print(f"Test  accuracy (NN classifier):{test_acc_clf:.3f}")

#Training/validation loss for the classifier
val_loss_clf=history_clf.history['val_loss']
loss_clf=history_clf.history['loss']

plt.figure()
plt.plot(val_loss_clf[0:])
plt.plot(loss_clf[0:])
plt.yscale('log')
plt.xlabel("epoch")
plt.ylabel("loss")
plt.grid()
plt.legend(['validation loss','loss'])
plt.title("Classification NN training/validation loss")
plt.show()



