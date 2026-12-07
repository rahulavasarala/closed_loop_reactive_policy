This project is called Closed Loop Reactive Diffusion Policy

It involves making reactive diffusion policy stay in distribution for tactile signals by finetuning the reactive decoder with PPO with a gaussian force tracking reward.

The evaluation is on a block picking task, where blocks are ooblong and can spawn anywhere on a plate,
and the robot does not know the width of the block.

The CL-RDP is compared to the RDP, and is evaluated on this task through 15 trials. 

The pressure data and trial data is available over here:

https://drive.google.com/drive/folders/1AuFn4qHd54EfAKtBCxDzNdJL5yZ_dMmX?usp=sharing