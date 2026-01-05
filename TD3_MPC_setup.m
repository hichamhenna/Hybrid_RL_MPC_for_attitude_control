% Setup program Reinforcement learning framwork
% for supervisory task with MPC (AOCS)
% Create AOCS Environment Interface with Bus

% Specify the model

mdl = 'MPC_Att_Control_TD3';

% Specify the path to the agent block.
blks = mdl + "/TD3_MPC";

% Initialization using the "conf_MPC" script
RL_task = 1; % to avoid running the sim within the script
conf_MPC
% Constants
Wlim = 1;
% Create the action and observation specification objects.

numobs = 6;
numAct = RL_MPC.RLOutDim;
lm = -ones(numobs,1);
obsInfo = rlNumericSpec([numobs 1],...
    'LowerLimit',-inf,...
    'UpperLimit',inf);
obsInfo.Name = 'observations';
obsInfo.Description = 'Q_error, W_error';

actInfo = rlNumericSpec([numAct 1],...
    'LowerLimit',-Wlim*ones(numAct,1),...
    'UpperLimit',Wlim*ones(numAct,1));
actInfo.Name = 'MPC_Scaling_Factors';
actInfo.Description = 'Q_weight, R_weight';

% Create the reinforcement learning environment.

env = rlSimulinkEnv(mdl,blks,obsInfo,actInfo);

env.ResetFcn = @(in)localResetFcn(in);

% Specify the simulation time Tf and the agent sample time Ts in seconds.

Ts_agent = RL_MPC.Ts*5;
Tf = RL_MPC.T_sim;

% Fix the random generator seed for reproducibility.

rng(0)
maxsteps = ceil(Tf/Ts_agent);

% Create TD3 Agent

% Agent options and creation

agentOptions = rlTD3AgentOptions("SampleTime",Ts_agent, ...
    "DiscountFactor", 0.999, ...
    "SaveExperienceBufferWithAgent",false,...
    "ResetExperienceBufferBeforeTraining",false,...
    "ExperienceBufferLength",2e6, ...
    "MiniBatchSize",256, ...
    "NumStepsToLookAhead",1, ...
    "TargetSmoothFactor",0.01, ...
    "TargetUpdateFrequency",2);

kernal_value = ones(RL_MPC.RLOutDim,1);
agentOptions.ExplorationModel = rl.option.OrnsteinUhlenbeckActionNoise;
agentOptions.ExplorationModel.StandardDeviation = 0.05*kernal_value;
agentOptions.ExplorationModel.StandardDeviationDecayRate = 5e-6*kernal_value;
agentOptions.ExplorationModel.StandardDeviationMin = 0.005*kernal_value;
agentOptions.TargetPolicySmoothModel.Variance = 0.02;
agentOptions.TargetPolicySmoothModel.VarianceDecayRate = 5e-5;

TD3_MPC = rlTD3Agent(getActor(obsInfo,numobs,actInfo,numAct),...
                    getCritic(obsInfo,numobs,actInfo,numAct),...
                    agentOptions);

% Agent training

maxepisodes = 6e3;

trainOpts = rlTrainingOptions(...
    'MaxEpisodes',maxepisodes,...
    'MaxStepsPerEpisode',maxsteps,...
    'ScoreAveragingWindowLength',40,...
    'Verbose',false,...
    'Plots','training-progress',...
    'StopTrainingCriteria','AverageReward',...
    'StopTrainingValue',0.5e6);

w=warning('off','all');
doTraining = true;

tr_out = train(TD3_MPC,env,trainOpts);

% Reset function
function in = localResetFcn(in)

% Maximum initial attitude error (rad)
theta_max = pi/6;   % e.g., 30 degrees

% Sample rotation angle
theta = theta_max * rand();

% Sample random rotation axis (uniform on S^2)
v = randn(3,1);
v = v / norm(v);

% Construct quaternion
q0 = cos(theta/2);
qv = sin(theta/2) * v;

q_ref = [q0; qv];

	   % Ensure shortest path
    if q_ref(1) < 0
        q_ref = -q_ref;
    end	
    omega_ref = [0; 0; 0];
    
    % Building the struct
    t = evalin('base','RL_MPC.time');
    Ref.time = t;
    q_ref_traj = repmat(q_ref', length(t), 1);
    omega_ref_traj = repmat(omega_ref', length(t), 1);
    traj = [q_ref_traj,omega_ref_traj];
    sig.values     = traj;
    sig.dimensions = 7;
    Ref.signals = sig;
    in = in.setVariable('Att_Ref', Ref);
    
end

function actor = getActor(observationInfo,numObservations,actionInfo,numActions)%,hiddenLayerSize)
actorNetwork = [
    featureInputLayer(numObservations,'Normalization','none','Name','State')
    fullyConnectedLayer(64, 'Name','actorFC1')
    reluLayer('Name','relu1')
    fullyConnectedLayer(32, 'Name','actorFC2')
    reluLayer('Name','relu2')
    fullyConnectedLayer(numActions,'Name','Action')
    tanhLayer('Name','tanh1')];
actorOptions = rlRepresentationOptions('LearnRate',3e-4,'GradientThreshold',1,'L2RegularizationFactor',0.001);
actor = rlDeterministicActorRepresentation(actorNetwork,observationInfo,actionInfo,...
    'Observation',{'State'},'Action',{'tanh1'},actorOptions);
end

function critic = getCritic(observationInfo,numObservations,actionInfo,numActions)%,hiddenLayerSize)
statePath = [featureInputLayer(numObservations,'Normalization','none','Name','State')
    fullyConnectedLayer(64,'Name','fc1')];
actionPath = [featureInputLayer(numActions, 'Normalization', 'none', 'Name','Action')
    fullyConnectedLayer(64, 'Name','fc2')];
commonPath = [additionLayer(2,'Name','add')
    reluLayer('Name','relu2')
    fullyConnectedLayer(32, 'Name','fc3')
    reluLayer('Name','relu3')
    fullyConnectedLayer(16, 'Name','fc4')
    fullyConnectedLayer(1, 'Name','CriticOutput')];
criticNetwork = layerGraph();
criticNetwork = addLayers(criticNetwork,statePath);
criticNetwork = addLayers(criticNetwork,actionPath);
criticNetwork = addLayers(criticNetwork,commonPath);
criticNetwork = connectLayers(criticNetwork,'fc1','add/in1');
criticNetwork = connectLayers(criticNetwork,'fc2','add/in2');

criticOptions = rlRepresentationOptions('LearnRate',3e-3,'GradientThreshold',1);
critic1 = rlQValueRepresentation(criticNetwork,observationInfo,actionInfo,...
    'Observation',{'State'},'Action',{'Action'},criticOptions);
critic2 = rlQValueRepresentation(criticNetwork,observationInfo,actionInfo,...
    'Observation',{'State'},'Action',{'Action'},criticOptions);

critic = [critic1,critic2];

end