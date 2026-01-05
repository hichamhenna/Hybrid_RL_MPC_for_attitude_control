function MPC_controller(block)

    setup(block);

end

function setup(block)

    % Ports
    block.NumInputPorts  = 3;   % e.g. state + RL supervisory action
                                % if RL included, this value is > 2
    block.NumOutputPorts = 3;   % MPC output torque / MPC cost
    D = evalin('base','RL_MPC');
    block.InputPort(1).Dimensions = D.SatDynOutDim; % sat states
    block.InputPort(2).Dimensions = D.RLOutDim; % RL actions (Q & R updates)
    block.InputPort(3).Dimensions = D.SatDynOutDim; % Ref trajectory
    block.OutputPort(1).Dimensions = D.SatDynInDim; % torques
    block.OutputPort(2).Dimensions = 1;             % scalar MPC cost
    block.OutputPort(3).Dimensions = 2;             % Q, R

    % Sample time
    block.SampleTimes = [D.Ts 0];
    
    % Parameters from workspace
    block.NumDialogPrms = 1;   
    

    % Methods
    block.RegBlockMethod('PostPropagationSetup', @DoPostPropSetup);
    block.RegBlockMethod('InitializeConditions', @Init);
    block.RegBlockMethod('Outputs', @Outputs);
    block.RegBlockMethod('SetInputPortSamplingMode', @SetInputPortSamplingMode);

end

function DoPostPropSetup(block)

    block.NumDworks = 1;

    block.Dwork(1).Name            = 'RL_MPC';
    block.Dwork(1).Dimensions      = 1;
    block.Dwork(1).DatatypeID      = 0;        % double / struct
    block.Dwork(1).Complexity      = 'Real';
    block.Dwork(1).UsedAsDiscState = true;

end

function Init(block)

    % Read params from the dialog (evaluated once)
    P = block.DialogPrm(1).Data;

    % Store inside DWork for future steps
    %block.Dwork(1).Data = P.StateX0;

end

function Outputs(block)
    P = block.DialogPrm(1).Data;
    x = block.InputPort(1).Data;
    ref = block.InputPort(3).Data;
    q_ref_current = ref(1:4);
    omega_ref = ref(5:7);
    
    factors = block.InputPort(2).Data; % RL effect
    tunQ = diag(factors(1:6));
    tunR = diag(factors(7:9));
    Q = tunQ*P.Q; % factors in the range 0.8 to 1.2
    R = tunR*P.R; % 


    % MPC
    % Define optimization problem for MPC
        
    [u, J_mpc] = compute_mpc_control(x, q_ref_current, omega_ref, ...
                               P.J, P.J_inv, P.Ts, P.Np, P.Nc, Q, R, P.u_min, P.u_max, P.options);

    block.OutputPort(1).Data = u;
    block.OutputPort(2).Data = J_mpc;
    block.OutputPort(3).Data = [Q(1,1) R(1,1)];

end


%% MPC Control Function
function [u_opt, J_mpc] = compute_mpc_control(x_current, q_ref, omega_ref, J, J_inv, ...
                                    dt, Np, Nc, Q, R, u_min, u_max, options)
      
    % Initial guess for control sequence
    u0 = zeros(3*Nc, 1);

    % Define cost function for MPC
    cost_fun = @(u_vec) mpc_cost_function(u_vec, x_current, q_ref, omega_ref, ...
                                         J, J_inv, dt, Np, Nc, Q, R);
    
    % Define constraints
    A = [];
    b = [];
    Aeq = [];
    beq = [];
    lb = u_min * ones(3*Nc, 1);
    ub = u_max * ones(3*Nc, 1);
    
    % Solve optimization problem
    u_opt_vec = fmincon(cost_fun, u0, A, b, Aeq, beq, lb, ub, [], options);
    
    % Extract first control action
    u_opt = u_opt_vec(1:3);
    
    J_mpc = mpc_cost_function( ...
    u_opt_vec, x_current, q_ref, omega_ref, ...
    J, J_inv, dt, Np, Nc, Q, R);
end

%% MPC Cost Function
function cost = mpc_cost_function(u_vec, x_current, q_ref, omega_ref, ...
                                 J, J_inv, dt, Np, Nc, Q, R)
    
    cost = 0;
    x_pred = x_current;
    
    % Reshape control vector
    U = reshape(u_vec, 3, Nc);
    
    for k = 1:Np
        % Get control input (use last control if beyond control horizon)
        if k <= Nc
            u_k = U(:,k);
        else
            u_k = U(:,Nc);
        end
        
        % Propagate dynamics
        x_pred = propagate_dynamics(x_pred, u_k, J, J_inv, dt);
        
        q_pred = x_pred(1:4);
        omega_pred = x_pred(5:7);
        
        % Quaternion error
        q_err = quaternion_error(q_pred, q_ref);
        
        % Angular velocity error
        omega_err = omega_pred - omega_ref;
        
        % State error vector
        state_err = [q_err(2:4); omega_err]; % Use vector part of quaternion error
        
        % Stage cost
        if k <= Nc
            stage_cost = state_err' * Q * state_err + u_k' * R * u_k;
        else
            stage_cost = state_err' * Q * state_err;
        end
        
        cost = cost + stage_cost;
    end
end

%% Satellite Dynamics Propagation
function x_next = propagate_dynamics(x, u, J, J_inv, dt)
    % Extract state
    q = x(1:4);
    omega = x(5:7);
    
    % Normalize quaternion
    q = q / norm(q);
    
    % Angular acceleration
    omega_dot = J_inv * (u - cross(omega, J * omega));
    
    % Quaternion kinematics
    Omega = [0, -omega(1), -omega(2), -omega(3);
             omega(1), 0, omega(3), -omega(2);
             omega(2), -omega(3), 0, omega(1);
             omega(3), omega(2), -omega(1), 0];
    
    q_dot = 0.5 * Omega * q;
    
    % Integrate using Runge-Kutta 4th order
    k1_q = q_dot;
    k1_omega = omega_dot;
    
    k2_q = 0.5 * Omega * (q + 0.5*dt*k1_q);
    k2_omega = J_inv * (u - cross(omega + 0.5*dt*k1_omega, J * (omega + 0.5*dt*k1_omega)));
    
    k3_q = 0.5 * Omega * (q + 0.5*dt*k2_q);
    k3_omega = J_inv * (u - cross(omega + 0.5*dt*k2_omega, J * (omega + 0.5*dt*k2_omega)));
    
    k4_q = 0.5 * Omega * (q + dt*k3_q);
    k4_omega = J_inv * (u - cross(omega + dt*k3_omega, J * (omega + dt*k3_omega)));
    
    q_next = q + (dt/6) * (k1_q + 2*k2_q + 2*k3_q + k4_q);
    omega_next = omega + (dt/6) * (k1_omega + 2*k2_omega + 2*k3_omega + k4_omega);
    
    % Normalize quaternion
    q_next = q_next / norm(q_next);

    x_next = [q_next; omega_next];
end

%% Quaternion Error Calculation
function q_err = quaternion_error(q, q_ref)
    % Calculate quaternion error: q_err = q_ref^-1 ⊗ q
    q_ref_conj = [q_ref(1); -q_ref(2:4)];
    
    q0_err = q_ref_conj(1)*q(1) - q_ref_conj(2)*q(2) - q_ref_conj(3)*q(3) - q_ref_conj(4)*q(4);
    q1_err = q_ref_conj(1)*q(2) + q_ref_conj(2)*q(1) + q_ref_conj(3)*q(4) - q_ref_conj(4)*q(3);
    q2_err = q_ref_conj(1)*q(3) - q_ref_conj(2)*q(4) + q_ref_conj(3)*q(1) + q_ref_conj(4)*q(2);
    q3_err = q_ref_conj(1)*q(4) + q_ref_conj(2)*q(3) - q_ref_conj(3)*q(2) + q_ref_conj(4)*q(1);
    
    q_err = [q0_err; q1_err; q2_err; q3_err];
    q_err = q_err / norm(q_err);
    % Ensure shortest path
    if q_err(1) < 0
        q_err = -q_err;
    end
end

function SetInputPortSamplingMode(block, idx, mode)

    % Set the sampling mode of the input port
    block.InputPort(idx).SamplingMode = mode;

    % Propagate the same sampling mode to all output ports
    for i = 1:block.NumOutputPorts
        block.OutputPort(i).SamplingMode = mode;
    end
end
