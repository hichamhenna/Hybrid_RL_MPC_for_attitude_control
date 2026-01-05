%% Simulation Parameters
RL_MPC.Ts = .25; % sample time
RL_MPC.T_sim = 20;             % Simulation time [s]
N = round(RL_MPC.T_sim/RL_MPC.Ts);    % Number of simulation steps
RL_MPC.time = RL_MPC.Ts:RL_MPC.Ts:RL_MPC.T_sim;
RL_MPC.SatDynInDim = 3; % torque dimension
RL_MPC.SatDynOutDim = 7; % state dimension [4 quat & 3 omega]
RL_MPC.RLOutDim = 9; % RL actions

% Inertia
RL_MPC.J = diag([4.0, 3.5, 5.2]);  % Inertia matrix [kg·m²]
RL_MPC.J_inv = inv(RL_MPC.J);      % Inverse inertia matrix

% Initial Conditions
RL_MPC.q0 = [1; 0; 0; 0];      % Initial quaternion [q0; q1; q2; q3]
RL_MPC.omega0 = [0; 0; 0];     % Initial angular velocity [rad/s]
q0dot = ones(4,1);
w0dot = ones(3,1);
RL_MPC.StateX0 = [RL_MPC.q0; RL_MPC.omega0; q0dot; w0dot];      % Initial state

%% MPC Parameters
RL_MPC.Np = 10;                % Prediction horizon
RL_MPC.Nc = 5;                 % Control horizon
RL_MPC.Q = diag([10, 10, 10, 1, 1, 1]);    % State weighting matrix
RL_MPC.R = 0.1 * eye(3);                   % Control weighting matrix
RL_MPC.options = optimoptions('fmincon', 'Display', 'off', ...
                      'Algorithm', 'interior-point', ...
                      'MaxIterations', 70, ...
                      'MaxFunctionEvaluations', 10000);
% Control constraints
RL_MPC.u_max = 0.1;            % Maximum control torque [N·m]
RL_MPC.u_min = -0.1;           % Minimum control torque [N·m]
%% Reference Trajectory Generation
% fprintf('Generating reference trajectory...\n');
% 
% % Target attitude (quaternion)
% RL_MPC.q_ref_final = [cos(pi/4); sin(pi/4)/sqrt(3); sin(pi/4)/sqrt(3); sin(pi/4)/sqrt(3)];%; % assigned from reset function of RL
% %[cos(pi/4); sin(pi/4)/sqrt(3); sin(pi/4)/sqrt(3); sin(pi/4)/sqrt(3)];
% RL_MPC.omega_ref = [0; 0; 0];  % Target angular velocity
% 
% % Generate smooth reference trajectory
% RL_MPC.q_ref_traj = zeros(4, N);
% RL_MPC.omega_ref_traj = zeros(3, N);
% 
% for k = 1:N
%     % Smooth transition from initial to final attitude
%     RL_MPC.alpha = min(1, (k*RL_MPC.Ts)/10);
%     RL_MPC.q_ref_traj(:,k) = quaternion_slerp(RL_MPC.q0, RL_MPC.q_ref_final, RL_MPC.alpha);
%     RL_MPC.omega_ref_traj(:,k) = RL_MPC.omega_ref;
% end
% RL_MPC.Att_Ref.time = RL_MPC.time;
% RL_MPC.Att_Ref.signals.values = [RL_MPC.q_ref_traj;RL_MPC.omega_ref_traj]';
% RL_MPC.Att_Ref.signals.dimensions = 7;
%% Run the simulation

if (RL_task == 0)
    simOut = sim('MPC_Att_Control.slx', ...
             'StopTime', num2str(RL_MPC.T_sim), ...
             'Solver','FixedStepDiscrete', ...
             'FixedStep', num2str(RL_MPC.Ts));
end


         
         
%% Spherical Linear Interpolation for Quaternions
function q_out = quaternion_slerp(q1, q2, t)
    % Ensure quaternions have the same sign (choose shortest path)
    if dot(q1, q2) < 0
        q2 = -q2;
    end
    
    cos_theta = dot(q1, q2);
    
    % If quaternions are very close, use linear interpolation
    if cos_theta > 0.9995
        q_out = (1-t)*q1 + t*q2;
        q_out = q_out / norm(q_out);
        return;
    end
    
    theta = acos(cos_theta);
    sin_theta = sin(theta);
    
    q_out = (sin((1-t)*theta)/sin_theta)*q1 + (sin(t*theta)/sin_theta)*q2;
    q_out = q_out / norm(q_out);
end