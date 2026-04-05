from pgmpy.models import DiscreteBayesianNetwork as BayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

def get_traffic_inference():
    # 1. Model Structure: Rain aur Peak Hour milkar Traffic decide karenge
    model = BayesianNetwork([('Rain', 'Traffic'), ('Peak_Hour', 'Traffic')])

    # 2. Defining Probabilities
    cpd_rain = TabularCPD(variable='Rain', variable_card=2, values=[[0.8], [0.2]])
    cpd_peak = TabularCPD(variable='Peak_Hour', variable_card=2, values=[[0.7], [0.3]])

    # P(Traffic | Rain, Peak_Hour)
    cpd_traffic = TabularCPD(
        variable='Traffic', variable_card=2, 
        values=[[0.9, 0.6, 0.5, 0.1],  # Low Traffic
                [0.1, 0.4, 0.5, 0.9]], # High Traffic
        evidence=['Rain', 'Peak_Hour'],
        evidence_card=[2, 2]
    )

    model.add_cpds(cpd_rain, cpd_peak, cpd_traffic)
    model.check_model() 
    return VariableElimination(model)

def predict_traffic(is_raining, is_peak_hour, infer_engine):
    result = infer_engine.query(variables=['Traffic'], evidence={'Rain': is_raining, 'Peak_Hour': is_peak_hour})
    return result.values[1] 

print("Ambulance Driver AI Brain Ready!")