%% RF model of sediment trapping/releasing from reservoirs 

%% load data
load('Reservoir_sediment_flushing')  %load 86 flushing event data
load('Reservoir_sediment_depo')  %load 89 deposition event data
KGE_all = zeros(1000,1);
iteration_max = 1000;
indices = zeros(43,44,1000);
for i = 1:iteration_max

%randomly select 43 flushing and 44 deposition events as training data
    flush_sample = 43;
    depo_sample = 44;
    indices_flush = randperm(b, flush_sample);
    indices_depo = randperm (m, depo_sample);
    flush_training = Reservoir_sediment_flushing(indices_flush);
    depo_training = Reservoir_sediment_depo(indices_depo);
    Training = [flush_training;depo_training];

%Testing data
All_data = [Reservoir_sediment_flushing; Reservoir_sediment_depo]
logical_indices = true(size(All_data,1), 1);
logical_indices(indices_flush,indices_depo) = false;
Testing = All_data(logical_indices,:);

%column 1 to 18: features; volume 19: sediment retention/flushing rate
    [n,m] = size(Training);
    features = Training(:,1:m-1);
    expt = Reservoir_sediment(:,m);
% Building RF
    rng(1);
    rf_model = TreeBagger(100, features, expt, 'OOBPrediction','on','OOBPredictorImportance','on','Method','regression');
    Error = oobError(model);
    Pred = predict(rf_model, Testing);
    Pred = str2double(Pred);
    kge = calculateKGE(Testing(:,end), Pred);
% Saving kge
    KGE_all(i,1)=kge;
    indices(:,:,i)= [indices_flush,indices_depo];
    disp(i);
end

%% RF model to identify source reservoirs 
load('Yangtze_Dam_CART') % load Yangtze dam data
% column 1-12: feature, column 13: predictor

pip install scikit-learn
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

def train_rf_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model
    
 pyenv('Version', 'path/to/C:/Users/dell/AppData/Local/Microsoft/WindowsApps/python');
 
 pyimport('rf_model');
 [n,m] = size(Dam_CART);
features = Dam_CART(:,1:m-2);
labels = Dam_CART(:,m);
 
model = rf_model.train_rf_model(features, labels);

prediction = model.predict(features);
disp(prediction);
    
