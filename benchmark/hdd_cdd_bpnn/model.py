"""Greek electricity paper (2023), Table 2: daily HDD/CDD + two-layer BPNN.

https://doi.org/10.3390/app13042719
7 -> 55 -> tanh -> 55 -> LeakyReLU(0.01) -> 1, linear output.
The paper does not specify the allocation of its '55 hidden neurons', the
LeakyReLU slope, initialization or shuffle policy; these choices are recorded.
Training: Adam, batch=1, lr=.01, drop by .1 every 400 epochs, 1000 epochs.
Batch=1 retains the original Numba online loop. Larger configurable batches use
vectorized NumPy gradients averaged over each actual batch (including the tail).
No validation/test feedback, early stopping, weight decay, or R dependency.
"""
import joblib
import numpy as np
from numba import njit
from sklearn.preprocessing import StandardScaler

HEATING_BASE = 18.0
COOLING_BASE = 24.0
FEATURE_NAMES = ['HDD', 'CDD', 'hour', 'weekday', 'holiday_weekend', 'lag24', 'lag168']


def degree_days(daily_mean_celsius):
    temperature = np.asarray(daily_mean_celsius, dtype=np.float64)
    return np.maximum(0., HEATING_BASE-temperature), np.maximum(0., temperature-COOLING_BASE)


def learning_rate(epoch):
    """epoch is zero based: epochs 1..400 use .01, 401..800 use .001."""
    return .01 * .1 ** (epoch // 400)


@njit(cache=True)
def online_adam_epoch(x, y, order, parameters, moment, variance, step, lr):
    d, h = 7, 55
    b1, w2, b2, w3, b3 = 385, 440, 3465, 3520, 3575
    a1, z2, a2 = np.empty(h), np.empty(h), np.empty(h)
    delta1, delta2 = np.empty(h), np.empty(h)
    gradient = np.empty(len(parameters))
    for row in order:
        for j in range(h):
            z = parameters[b1+j]
            for k in range(d):
                z += parameters[j*d+k] * x[row,k]
            a1[j] = np.tanh(z)
        for j in range(h):
            z = parameters[b2+j]
            for k in range(h):
                z += parameters[w2+j*h+k] * a1[k]
            z2[j] = z
            a2[j] = z if z >= 0 else .01*z
        predicted = parameters[b3]
        for j in range(h):
            predicted += parameters[w3+j] * a2[j]
        error = predicted-y[row]
        for j in range(h):
            delta2[j] = error*parameters[w3+j]*(1. if z2[j] > 0 else .01)
        for k in range(h):
            derivative = 0.
            for j in range(h):
                derivative += parameters[w2+j*h+k]*delta2[j]
            delta1[k] = derivative*(1.-a1[k]*a1[k])
        for j in range(h):
            for k in range(d):
                gradient[j*d+k] = delta1[j]*x[row,k]
            gradient[b1+j] = delta1[j]
            for k in range(h):
                gradient[w2+j*h+k] = delta2[j]*a1[k]
            gradient[b2+j] = delta2[j]
            gradient[w3+j] = error*a2[j]
        gradient[b3] = error
        step += 1
        correction1, correction2 = 1.-.9**step, 1.-.999**step
        for j in range(len(parameters)):
            moment[j] = .9*moment[j]+.1*gradient[j]
            variance[j] = .999*variance[j]+.001*gradient[j]*gradient[j]
            parameters[j] -= lr*(moment[j]/correction1)/(np.sqrt(variance[j]/correction2)+1e-8)
    return step


def minibatch_adam_epoch(x, y, order, parameters, moment, variance, step, lr, batch_size):
    """One Adam update per batch, gradient of mean half-squared error."""
    gradient = np.empty_like(parameters)
    for start in range(0, len(order), int(batch_size)):
        rows = order[start:start+int(batch_size)]
        batch = x[rows]
        w1 = parameters[:385].reshape(55,7)
        w2 = parameters[440:3465].reshape(55,55)
        w3 = parameters[3520:3575]
        first = np.tanh(batch@w1.T+parameters[385:440])
        second_pre = first@w2.T+parameters[3465:3520]
        second = np.where(second_pre>=0,second_pre,.01*second_pre)
        delta = (second@w3+parameters[3575]-y[rows])/len(rows)
        delta2 = delta[:,None]*w3[None,:]*np.where(second_pre>0,1.,.01)
        delta1 = (delta2@w2)*(1.-first*first)
        gradient[:385] = (delta1.T@batch).ravel()
        gradient[385:440] = delta1.sum(axis=0)
        gradient[440:3465] = (delta2.T@first).ravel()
        gradient[3465:3520] = delta2.sum(axis=0)
        gradient[3520:3575] = second.T@delta
        gradient[3575] = delta.sum()
        step += 1
        moment *= .9
        moment += .1*gradient
        variance *= .999
        variance += .001*gradient*gradient
        parameters -= lr*(moment/(1.-.9**step))/(np.sqrt(variance/(1.-.999**step))+1e-8)
    return step


class UnrestrictedModel:
    # Array-based fit/predict/save interface, independent of the R/U torch trainer.
    BACKEND = 'sklearn'

    def __init__(self, pred_len=1, *, epochs=1000, seed=42, batch_size=1):
        if int(epochs) < 1:
            raise ValueError('hdd_bpnn_epochs must be positive')
        self.pred_len, self.epochs, self.seed = pred_len, int(epochs), int(seed)
        if int(batch_size) < 1:
            raise ValueError('hdd_bpnn_batch_size must be positive')
        self.batch_size = int(batch_size)

    @classmethod
    def from_seq(cls, seq, *, use_his_temp=False, epochs=1000, batch_size=1):
        from utils import get_active_seed
        return cls(np.asarray(seq['forecast_time']).shape[1],epochs=epochs,seed=get_active_seed(),batch_size=batch_size)

    @staticmethod
    def _features(seq):
        x = np.asarray(seq['hdd_features'],dtype=np.float64)
        if x.shape != (np.asarray(seq['forecast_time']).size,7) or not np.isfinite(x).all():
            raise ValueError('HDD/CDD-BPNN requires finite features with shape (n_predictions, 7)')
        return x

    def _predict_array(self,x):
        p = self.parameters_
        first = np.tanh(x@p[:385].reshape(55,7).T+p[385:440])
        second = first@p[440:3465].reshape(55,55).T+p[3465:3520]
        second = np.where(second>=0,second,.01*second)
        return second@p[3520:3575]+p[3575]

    def fit(self,seq_train,y_train,*,temp_input_train=None,**unused):
        self.scaler_ = StandardScaler()
        x = np.ascontiguousarray(self.scaler_.fit_transform(self._features(seq_train)))
        y = np.asarray(y_train,dtype=np.float64).ravel()
        if len(x)!=len(y) or not np.isfinite(y).all():
            raise ValueError('Training loads must be finite and match the number of feature rows')
        rng = np.random.default_rng(self.seed)
        self.parameters_ = np.zeros(3576,dtype=np.float64)
        for start,stop,fan_in,fan_out in [(0,385,7,55),(440,3465,55,55),(3520,3575,55,1)]:
            bound=np.sqrt(6./(fan_in+fan_out))
            self.parameters_[start:stop]=rng.uniform(-bound,bound,stop-start)
        moment,variance=np.zeros_like(self.parameters_),np.zeros_like(self.parameters_)
        step=0;self.loss_history_=[]
        for epoch in range(self.epochs):
            order=rng.permutation(len(x))
            if self.batch_size==1:
                step=online_adam_epoch(x,y,order,self.parameters_,moment,variance,step,learning_rate(epoch))
            else:
                step=minibatch_adam_epoch(x,y,order,self.parameters_,moment,variance,step,learning_rate(epoch),self.batch_size)
            loss=float(np.mean((self._predict_array(x)-y)**2))
            if not np.isfinite(loss):
                raise RuntimeError(f'HDD/CDD-BPNN produced a nonfinite loss at epoch {epoch+1}')
            self.loss_history_.append(loss)
            if epoch==0 or (epoch+1)%100==0 or epoch+1==self.epochs:
                print(f'[hdd_cdd_bpnn] epoch={epoch+1}/{self.epochs} batch={self.batch_size} lr={learning_rate(epoch):g} train_mse={loss:.6g}',flush=True)
        self.fit_info_={
            'implementation':('python_numba_online_adam' if self.batch_size==1 else 'python_numpy_minibatch_adam'),'feature_names':FEATURE_NAMES,
            'heating_base_celsius':HEATING_BASE,'cooling_base_celsius':COOLING_BASE,
            'hidden_layers':[55,55],'activations':['tanh','leaky_relu'],'leaky_relu_slope':.01,
            'normalization':'z_score_fit_trainval','output_activation':'linear',
            'optimizer':'Adam','adam_betas':[.9,.999],'adam_epsilon':1e-8,
            'loss':'half_squared_error','batch_size':self.batch_size,'initial_learning_rate':.01,
            'learning_rate_drop_period':400,'learning_rate_drop_factor':.1,
            'epochs_completed':self.epochs,'optimizer_steps':step,'train_mse':self.loss_history_[-1],
            'initialization':'Glorot uniform, zero bias','shuffle':'seeded permutation each epoch',
            'early_stopping':False,'validation_or_test_feedback':False,
            'paper_implementation_choices':'55 neurons in each hidden layer; tanh then LeakyReLU(0.01); paper does not specify these details unambiguously',
        }
        return {'train_loss':self.loss_history_[-1],'val_loss':float('nan')}

    def predict(self,seq,temp_input=None):
        x=self.scaler_.transform(self._features(seq))
        result=self._predict_array(x)
        if not np.isfinite(result).all():raise ValueError('BPNN predictions contain nonfinite values')
        return result.reshape(np.asarray(seq['forecast_time']).shape).astype(np.float32)

    def save(self,path):joblib.dump(self,path)


RestrictedModel = UnrestrictedModel  # Registry compatibility; main uses only the standalone model.
