function SAT_dyn(block)

    setup(block);

end

function setup(block)

    block.NumInputPorts  = 1;       % MPC torque
    block.NumOutputPorts = 1;       % next state
    D = evalin('base','RL_MPC');
    block.InputPort(1).Dimensions = D.SatDynInDim; % torque dimension
    block.OutputPort(1).Dimensions = (D.SatDynOutDim*2); % propagated state dimension

%    block.Dwork(1).Dimensions = D.SatDynOutDim;
     
    block.SampleTimes = [D.Ts 0];
    
    % Parameters from workspace
    block.NumDialogPrms = 1;   
 
    
    % Methods
    block.RegBlockMethod('PostPropagationSetup', @DoPostPropSetup);
    block.RegBlockMethod('InitializeConditions', @Init);
    block.RegBlockMethod('Outputs', @Outputs);
    block.RegBlockMethod('Update', @Update);

end

function DoPostPropSetup(block)

    block.NumDworks = 1;

    block.Dwork(1).Name            = 'RL_MPC';
    block.Dwork(1).Dimensions      = 14;
    block.Dwork(1).DatatypeID      = 0;        % double / struct
    block.Dwork(1).Complexity      = 'Real';
    block.Dwork(1).UsedAsDiscState = true;

end

function Init(block)
    % Read params from the dialog (evaluated once)
    P = block.DialogPrm(1).Data;

    % Store inside DWork for future steps
    block.Dwork(1).Data = P.StateX0;
end

function Outputs(block)
    block.OutputPort(1).Data = block.Dwork(1).Data;
end

function Update(block)
    P = block.DialogPrm(1).Data;
    x = block.Dwork(1).Data;
    u = block.InputPort(1).Data;
    J = P.J;
    J_inv = P.J_inv;
    dt = P.Ts;
    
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
        
    block.Dwork(1).Data = [q_next; omega_next; q_dot; omega_dot];   % propagated state

end
