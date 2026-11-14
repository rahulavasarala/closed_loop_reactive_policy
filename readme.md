The thesis of this project is a two stage RL framework for better imitating tactile data from diffusion policy

It involves real world online RL depolyment, and I will limit this to 10 - 20 dpeloyments of the policy to collect
my offline dataset -- some sort of Offline RL algorithm will be run to basically train the policy. This will most likely 
be iql. 

We will have a scanning engine which will search the expert demonstrations and create rewards for the rl agent coming
up with micro torques to the joints ---

the setup will be a franka panda with a gripper -- and the objects will be blocks where the gripper has to exert some sort of fixed pressure on them. The aim of the policy is to learn closed loop control with a reactive diffusion policy
backbone which will run at 30 hz when all the other data is at 10 htz ---

Create a simple dataset visualization tool -- to see the data --

Step 1: create the simulation with the robot and the 6d pose of the objects -- 

Step 2: Make the simulation take in control torques, make a parallel version of the pipeline for rl simulation later.

Step 3: Make the camera stream

The controller will be a light weight position controller in operational space --- 

The control law will be -- Joint Space control equations --- use Dynamic consistent task inverse jacobian to run the simulator -- and then develop the control law and project back -- Khatib philosophy way of doing things