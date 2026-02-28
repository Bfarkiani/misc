import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

def R_Squared(X,Y,W):
    #always cautious!
    X=np.array(X)
    Y=np.array(Y).reshape(-1)
    W=np.array(W).reshape(-1)

    Y_pred=X@W
    mse = np.mean((Y - Y_pred)**2)
    #ddof=0 because MSE is divided by N
    var = np.var(Y, ddof=0)
    return 1-((mse)/(var))
def MSE(X,Y,W):
    X=np.array(X)
    Y=np.array(Y).reshape(-1)
    W=np.array(W).reshape(-1)
    Y_pred=X@W
    return np.mean((Y-Y_pred)**2)

def train_linear_regression_OLS(X_train,Y_train):
    X_train=np.array(X_train)
    Y_train=np.array(Y_train)   
    return np.linalg.pinv(X_train.T@X_train)@X_train.T@Y_train


def train_gradient_descent(X_train,Y_train,learning_rate=0.01,epoch=10000000):
    #gradient descent with adaptive learning rate. 
    #We capped it by number of iterations but main stopping criteria is the change in loss
    X_train=np.array(X_train)
    Y_train=np.array(Y_train).reshape(-1)   
    W=np.ones(X_train.shape[1])
    grad_norm=0
    previous_loss = np.inf
    
    for i in range(epoch):
        Y_pred=X_train@W
        loss=np.mean((Y_pred-Y_train)**2)
        #adaptive learning rate based on slides (bounded)
        if i>2:
            if loss>previous_loss:
                learning_rate=max(learning_rate*0.5,10**-10)
            else:
                learning_rate=min(learning_rate*1.1,1)
        grad=2*(X_train.T@(Y_pred-Y_train))/X_train.shape[0]
        grad_norm=np.linalg.norm(grad)
        delta=learning_rate*grad
        W=W-delta
        previous_loss=loss
        if grad_norm<10**-6:
            break
    print(f"Last Epoch: {i}, Loss: {loss}, grad_norm: {grad_norm}, learning_rate: {learning_rate}")
    return W,grad_norm

def train_gradient_descent_withPlot(X_train,Y_train,learning_rate=0.01,epoch=10000000):
    #gradient descent with adaptive learning rate. 
    #We capped it by number of iterations but main stopping criteria is the change in loss
    X_train=np.array(X_train)
    Y_train=np.array(Y_train).reshape(-1)   
    W=np.ones(X_train.shape[1])
    grad_norm=0
    previous_loss = np.inf
    MSE_LOSS=[]
    for i in range(epoch):
        Y_pred=X_train@W
        loss=np.mean((Y_pred-Y_train)**2)
        MSE_LOSS.append(loss)
        #adaptive learning rate based on slides (bounded)
        if i>2:
            if loss>previous_loss:
                learning_rate=max(learning_rate*0.5,10**-10)
            else:
                learning_rate=min(learning_rate*1.1,1)
        grad=2*(X_train.T@(Y_pred-Y_train))/X_train.shape[0]
        grad_norm=np.linalg.norm(grad)
        delta=learning_rate*grad
        W=W-delta
        previous_loss=loss
        if grad_norm<10**-6:
            break
    print(f"Last Epoch: {i}, Loss: {loss}, grad_norm: {grad_norm}, learning_rate: {learning_rate}")
    return W,grad_norm,MSE_LOSS

def PartA():
    print("------------------Summary--------")
    print(df.info())
    print(df.describe(include="all"))
    print("------------------Correlation--------")
    corr=df.corr(numeric_only=True,method="pearson")
    pd.DataFrame(corr).to_csv("Correlation.csv",index=False)
    sns.heatmap(corr,annot=True)
    plt.savefig("Correlation.png",bbox_inches='tight', pad_inches=0)
    plt.show()
    print("------------------Histograms--------")
    df.hist(figsize=(15,15))
    plt.savefig("Histograms.png",bbox_inches='tight', pad_inches=0)
    plt.show()
    print("------------------Box Plots--------")
    for col in df.columns:
        plt.figure()
        sns.boxplot(y=df[col])
        plt.savefig(f"BoxPlot_{col}.png",bbox_inches='tight', pad_inches=0)
        plt.show()
    df.boxplot(figsize=(15,15))
    plt.savefig("BoxPlots_all.png",bbox_inches='tight', pad_inches=0)
    plt.show()


def PartB1(X_train,X_test,Y_train,Y_test):
    #one model for each feature, in both standardization and non-standardization
    #first with non-standardization
    print("====================Running single variate models (non standardized)")
    train_R2_GD={}
    test_R2_GD={}
    train_MSE_GD={}
    test_MSE_GD={}
    weights_GD={}
    X_train_mean=X_train.mean()
    X_train_std=X_train.std()
    w_df=pd.DataFrame(columns=["Feature","Bias","Weight"])
    train_R2_df=pd.DataFrame(columns=["Feature","R2"])
    test_R2_df=pd.DataFrame(columns=["Feature","R2"])
    train_MSE_df=pd.DataFrame(columns=["Feature","MSE"])
    test_MSE_df=pd.DataFrame(columns=["Feature","MSE"])
    for feature in X_train.columns:
        print(f"Analyzing non-standardized feature {feature} ....")
        X_train_feature=X_train[[feature]].copy()
        X_test_feature=X_test[[feature]].copy()
        y_train_feature=Y_train
        y_test_feature=Y_test
        #adding bias as a feature with weight 1
        X_train_feature.insert(loc=0,column='bias',value=1)
        X_test_feature.insert(loc=0,column='bias',value=1)
        #we use a bit larger learning rate 
        if feature in ["Superplasticizer"]:
            W,diff=train_gradient_descent(X_train_feature,y_train_feature,learning_rate=0.001)
        elif feature in ["Water", "Coarse_Aggregate","Fine_Aggregate"]:
            W,diff=train_gradient_descent(X_train_feature,y_train_feature,learning_rate=0.00000001)
        else:
            W,diff=train_gradient_descent(X_train_feature,y_train_feature,learning_rate=0.00001)
        train_R2_df.loc[len(train_R2_df)]=[feature,R_Squared(X_train_feature,y_train_feature,W)]
        test_R2_df.loc[len(test_R2_df)]=[feature,R_Squared(X_test_feature,y_test_feature,W)]
        train_MSE_df.loc[len(train_MSE_df)]=[feature,MSE(X_train_feature,y_train_feature,W)]
        test_MSE_df.loc[len(test_MSE_df)]=[feature,MSE(X_test_feature,y_test_feature,W)]
        w_df.loc[len(w_df)]=[feature,W[0],W[1]]
        weights_GD[feature]=W

    print("Non-Standardized train R2")
    print(train_R2_df)
    print("Non-Standardized test R2")
    print(test_R2_df)
    columns=X_train.columns.tolist()
    train_R2_df.to_csv("Non_standardized_train_R2.csv" ,index=False)
    test_R2_df.to_csv("Non_standardized_test_R2.csv",index=False)
    train_MSE_df.to_csv("Non_standardized_train_MSE.csv",index=False)
    test_MSE_df.to_csv("Non_standardized_test_MSE.csv",index=False)
    w_df.to_csv("Non_standardized_weights.csv",index=False)

    print("---------------------------------------------------------------------")
    print("====================Running single variate models (standardized)")
    #then with standardization
    w_df=pd.DataFrame(columns=["Feature","Bias","Weight"])
    train_R2_df=pd.DataFrame(columns=["Feature","R2"])
    test_R2_df=pd.DataFrame(columns=["Feature","R2"])
    train_MSE_df=pd.DataFrame(columns=["Feature","MSE"])
    test_MSE_df=pd.DataFrame(columns=["Feature","MSE"])
    X_train_standardized=(X_train-X_train_mean)/X_train_std.replace(0,1)
    X_test_standardized=(X_test-X_train_mean)/X_train_std.replace(0,1)

    for feature in X_train_standardized.columns:
        print(f"Analyzing standardized feature {feature} ....")
        X_train_feature=X_train_standardized[[feature]].copy()
        X_test_feature=X_test_standardized[[feature]].copy()
        y_train_feature=Y_train
        y_test_feature=Y_test
        X_train_feature.insert(loc=0,column='bias',value=1)
        X_test_feature.insert(loc=0,column='bias',value=1)
        #0.01 is fine for standardized data
        W,diff=train_gradient_descent(X_train_feature,y_train_feature,learning_rate=0.01)
        train_R2_df.loc[len(train_R2_df)]=[feature,R_Squared(X_train_feature,y_train_feature,W)]
        test_R2_df.loc[len(test_R2_df)]=[feature,R_Squared(X_test_feature,y_test_feature,W)]
        train_MSE_df.loc[len(train_MSE_df)]=[feature,MSE(X_train_feature,y_train_feature,W)]
        test_MSE_df.loc[len(test_MSE_df)]=[feature,MSE(X_test_feature,y_test_feature,W)]
        w_df.loc[len(w_df)]=[feature,W[0],W[1]]
    print("Standardized train R2")
    print(train_R2_df)
    print("Standardized test R2")
    print(test_R2_df)
    train_R2_df.to_csv("Standardized_train_R2.csv",index=False)
    test_R2_df.to_csv("Standardized_test_R2.csv",index=False)
    train_MSE_df.to_csv("Standardized_train_MSE.csv",index=False)
    test_MSE_df.to_csv("Standardized_test_MSE.csv",index=False)
    w_df.to_csv("Standardized_weights.csv",index=False)

def PartB2(X_train,X_test,Y_train,Y_test):
    #same as part B1 but all features are used for model, so we only have one model
    #first with non-standardization
    print("====================Running multivariate models (non standardized)")
    df_results_non_standardized=pd.DataFrame(columns=["Feature","Value"])
    X_train_nonstandard=X_train.copy()
    X_test_nonstandard=X_test.copy()
    X_train_nonstandard.insert(loc=0,column='bias',value=1)
    X_test_nonstandard.insert(loc=0,column='bias',value=1)
    W,diff=train_gradient_descent(X_train_nonstandard,Y_train,learning_rate=0.00001)
    w_df_non=pd.DataFrame([W],columns=X_train_nonstandard.columns)
    w_df_non.to_csv("B2_non_standardized_weights.csv",index=False)
    print(f"Non-Standardized train R2: {R_Squared(X_train_nonstandard,Y_train,W)}")
    df_results_non_standardized.loc[len(df_results_non_standardized)]=["R2_train",R_Squared(X_train_nonstandard,Y_train,W)]
    print(f"Non-Standardized test R2: {R_Squared(X_test_nonstandard,Y_test,W)}")
    df_results_non_standardized.loc[len(df_results_non_standardized)]=["R2_test",R_Squared(X_test_nonstandard,Y_test,W)]
    print(f"Non-Standardized train MSE: {MSE(X_train_nonstandard,Y_train,W)}")
    df_results_non_standardized.loc[len(df_results_non_standardized)]=["MSE_train",MSE(X_train_nonstandard,Y_train,W)]
    print(f"Non-Standardized test MSE: {MSE(X_test_nonstandard,Y_test,W)}")
    df_results_non_standardized.loc[len(df_results_non_standardized)]=["MSE_test",MSE(X_test_nonstandard,Y_test,W)]
    df_results_non_standardized.to_csv("Single_model_non_standardized.csv",index=False)
    #Just to verify with OLS number:
    W_OLS=train_linear_regression_OLS(X_train_nonstandard,Y_train)
    print("----------------Verification with OLS----------------")
    print(f"Non-Standardized train R2 (OLS): {R_Squared(X_train_nonstandard,Y_train,W_OLS)}")
    print(f"Non-Standardized test R2 (OLS): {R_Squared(X_test_nonstandard,Y_test,W_OLS)}")
    print(f"Non-Standardized train MSE (OLS): {MSE(X_train_nonstandard,Y_train,W_OLS)}")
    print(f"Non-Standardized test MSE (OLS): {MSE(X_test_nonstandard,Y_test,W_OLS)}")
    
    #then with standardization
    print("====================Running multivariate models (standardized)")
    df_results_standardized=pd.DataFrame(columns=["Feature","Value"])
    X_train_mean=X_train.mean()
    X_train_std=X_train.std()
    X_train_standard=(X_train-X_train_mean)/X_train_std.replace(0,1)
    X_test_standard=(X_test-X_train_mean)/X_train_std.replace(0,1)
    X_train_standard.insert(loc=0,column='bias',value=1)
    X_test_standard.insert(loc=0,column='bias',value=1)
    W,diff,MSE_LOSS=train_gradient_descent_withPlot(X_train_standard,Y_train,learning_rate=0.01)
    w_df_std=pd.DataFrame([W],columns=X_train_standard.columns)
    w_df_std.to_csv("B2_standardized_weights.csv",index=False)
    plt.title("MSE Loss")
    plt.xlabel("Iteration")
    plt.ylabel("MSE Loss")
    plt.plot(range(len(MSE_LOSS)),MSE_LOSS)
    plt.savefig("MSE_LOSS_standardized.png",bbox_inches='tight', pad_inches=0)
    plt.show()
    print(f"Standardized_train R2: {R_Squared(X_train_standard,Y_train,W)}")
    df_results_standardized.loc[len(df_results_standardized)]=['R2_train',R_Squared(X_train_standard,Y_train,W)]
    print(f"Standardized_test R2: {R_Squared(X_test_standard,Y_test,W)}")
    df_results_standardized.loc[len(df_results_standardized)]=['R2_test',R_Squared(X_test_standard,Y_test,W)]
    print(f"Standardized_train MSE: {MSE(X_train_standard,Y_train,W)}")
    df_results_standardized.loc[len(df_results_standardized)]=['MSE_train',MSE(X_train_standard,Y_train,W)]
    print(f"Standardized_test MSE: {MSE(X_test_standard,Y_test,W)}")
    df_results_standardized.loc[len(df_results_standardized)]=['MSE_test',MSE(X_test_standard,Y_test,W)]
    df_results_standardized.to_csv("Single_model_standardized.csv",index=False)
    #Just to verify with OLS number:
    W_OLS=train_linear_regression_OLS(X_train_standard,Y_train)
    print(f"Standardized_train R2 (OLS): {R_Squared(X_train_standard,Y_train,W_OLS)}")
    print(f"Standardized_test R2 (OLS): {R_Squared(X_test_standard,Y_test,W_OLS)}")
    print(f"Standardized_train MSE (OLS): {MSE(X_train_standard,Y_train,W_OLS)}")
    print(f"Standardized_test MSE (OLS): {MSE(X_test_standard,Y_test,W_OLS)}")
    
def PartC(X_train,X_test,Y_train,Y_test):
    #we use statsmodel to do regression and get p-values    
    #First with non-standardized data
    X_train_nonstandard=X_train.copy()
    X_test_nonstandard=X_test.copy()
    X_train_nonstandard.insert(loc=0,column='bias',value=1)
    X_test_nonstandard.insert(loc=0,column='bias',value=1)
    model_nonstandard=sm.OLS(Y_train,X_train_nonstandard)
    model_nonstandard_train=model_nonstandard.fit()
    print("++++++++++++++ Non-standardized train data summary ++++++++++++++")
    with open("non_standardized_model.txt", "w") as f:
        f.write(model_nonstandard_train.summary().as_text())
    print(f"Condition number (measure of multicollinearity): {model_nonstandard_train.condition_number}")
    print(f"Non-standardized train R2: {model_nonstandard_train.rsquared}")
    print(f"Non-standardized train MSE: {MSE(X_train_nonstandard,Y_train,model_nonstandard_train.params)}")
    print("+++++++++++++++++++++Non-standardized test data summary+++++++++++++++++++++")
    output=model_nonstandard_train.predict(X_test_nonstandard)
    print(f"Non-standarized test MSE (Direct): {np.mean((Y_test-output)**2)}")
    print(f"Non-standarized test R2 (Direct): {1-np.mean((Y_test-output)**2)/np.var(Y_test,ddof=0)}")
    print(f"Non-standardized test MSE: {MSE(X_test_nonstandard,Y_test,model_nonstandard_train.params)}")
    print(f"Non-standardized test R2: {R_Squared(X_test_nonstandard,Y_test,model_nonstandard_train.params)}")
    print("++++++++++++++ Non-standardized train data summary ++++++++++++++")
    print(model_nonstandard_train.summary())


    #then with standardized data
    X_train_standard=X_train.copy()
    X_test_standard=X_test.copy()
    X_train_mean=X_train.mean()
    X_train_std=X_train.std()
    X_train_standard=(X_train_standard-X_train_mean)/X_train_std.replace(0,1)
    X_test_standard=(X_test_standard-X_train_mean)/X_train_std.replace(0,1)
    X_train_standard.insert(loc=0,column='bias',value=1)
    X_test_standard.insert(loc=0,column='bias',value=1)
    model_standard=sm.OLS(Y_train,X_train_standard)
    model_standard_train=model_standard.fit()
    print("++++++++++++++ Standardized train data summary ++++++++++++++")
    with open("standardized_model.txt", "w") as f:
        f.write(model_standard_train.summary().as_text())
    print(f"Condition number (measure of multicollinearity): {model_standard_train.condition_number}")
    print(f"Standardized train R2: {model_standard_train.rsquared}")
    print(f"Standardized train MSE: {MSE(X_train_standard,Y_train,model_standard_train.params)}")
    print("+++++++++++++++++++++Standardized test data summary+++++++++++++++++++++")
    standardized_model_test=model_standard_train.predict(X_test_standard)
    print(f"Standardized test MSE (Direct): {np.mean((Y_test-standardized_model_test)**2)}")
    print(f"Standardized test R2 (Direct): {1-np.mean((Y_test-standardized_model_test)**2)/np.var(Y_test,ddof=0)}")
    print(f"Standardized test MSE: {MSE(X_test_standard,Y_test,model_standard_train.params)}")
    print(f"Standardized test R2: {R_Squared(X_test_standard,Y_test,model_standard_train.params)}")
    print("++++++++++++++ Standardized data summary ++++++++++++++")
    print(model_standard_train.summary())

    #then we transform data with log
    X_train_log=np.log(X_train+1)
    X_test_log=np.log(X_test+1)
    X_train_log.insert(loc=0,column='bias',value=1)
    X_test_log.insert(loc=0,column='bias',value=1)
    model_log=sm.OLS(Y_train,X_train_log)
    model_log_train=model_log.fit()
    print("++++++++++++++ Log transformed train data summary ++++++++++++++")
    with open("log_model.txt", "w") as f:
        f.write(model_log_train.summary().as_text())
    print(f"Condition number (measure of multicollinearity): {model_log_train.condition_number}")
    print(f"Log transformed train R2: {model_log_train.rsquared}")
    print("+++++++++++++++++++++Log transformed test data summary+++++++++++++++++++++")
    log_model_test=model_log_train.predict(X_test_log)
    print(f"Log transformed test MSE (Direct): {np.mean((Y_test-log_model_test)**2)}")
    print(f"Log transformed test R2 (Direct): {1-np.mean((Y_test-log_model_test)**2)/np.var(Y_test,ddof=0)}")
    print(f"Log transformed test MSE: {MSE(X_test_log,Y_test,model_log_train.params)}")
    print(f"Log transformed test R2: {R_Squared(X_test_log,Y_test,model_log_train.params)}")
    print("++++++++++++++ Log transformed data summary ++++++++++++++")
    print(model_log_train.summary())

    
if __name__ == "__main__":
    pd.set_option('display.max_columns', None)
    df=pd.read_csv("Concrete_Data.csv")
    df.columns=['Cement','Blast','Fly_Ash','Water','Superplasticizer','Coarse_Aggregate','Fine_Aggregate','Age','Strength']
    Y=df['Strength']
    X=df.drop('Strength',axis=1)
    #header is row 0 and we need to pick 501 to 631 as test data
    X_test=X.iloc[500:630]
    Y_test=Y.iloc[500:630]
    X_train=X.drop(index=X_test.index)
    Y_train=Y.drop(index=Y_test.index)

    ###Part A
    PartA()
    
    ###Part B
    #test1 GD
    X=pd.DataFrame([[1,3,4,5]])
    y=pd.DataFrame([4])
    W,diff=train_gradient_descent(X,y,learning_rate=0.1,epoch=1)
    print("+++++++++++++++++++++Test 1+++++++++++++++++++++")
    print(f"W: {W}")
    print(f"diff: {diff}")

    #test2 GD
    X = pd.DataFrame([
        [1, 3, 4, 4],
        [1, 4, 2, 1],
        [1, 10, 2, 5],
        [1, 3, 4, 5],
        [1, 11, 1, 1],
    ])
    y = pd.DataFrame([3, 2, 8, 4, 5])
    W,diff=train_gradient_descent(X,y,learning_rate=0.1,epoch=1)
    print("+++++++++++++++++++++Test 2+++++++++++++++++++++")
    print(f"W: {W}")
    print(f"diff: {diff}")
    ####Main Part B
    PartB1(X_train,X_test,Y_train,Y_test)
    PartB2(X_train,X_test,Y_train,Y_test)

    ###Part C
    PartC(X_train,X_test,Y_train,Y_test)