import lightgbm as lgb
def A(seed): return lambda: lgb.LGBMClassifier(n_estimators=250,learning_rate=0.03,num_leaves=8,min_child_samples=40,subsample=0.7,subsample_freq=1,colsample_bytree=0.5,reg_lambda=5,verbose=-1,n_jobs=2,random_state=seed)
def B(seed): return lambda: lgb.LGBMClassifier(n_estimators=400,learning_rate=0.02,num_leaves=16,min_child_samples=60,subsample=0.7,subsample_freq=1,colsample_bytree=0.3,reg_lambda=10,verbose=-1,n_jobs=2,random_state=seed)
