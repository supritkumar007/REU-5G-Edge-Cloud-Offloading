# Multi-Objective Intelligent Task Offloading in a 5G-Enabled Edge-Cloud Continuum

Research Experience for Undergraduates (REU) at KLE Technological University, Hubballi  
Supritkumar R Pagalapur, supervised by Dr. Narayan D G

The scheduler decides whether to run a task on the local device, an edge node, or the cloud. It uses telemetry to predict resource demand with a GRU and assess network topology with a graph attention network. A mixed-integer linear program selects the execution tier. When it selects the edge, a PPO policy chooses among feasible nodes and a safety check validates the choice.

## Repository guide

| Directory | Contents |
| --- | --- |
| [REU_Project](REU_Project/) | Python decision service, trained models, edge worker deployments, evaluation scripts and tests |
| [REU_Cloud](REU_Cloud/) | Express storage service, Dockerfile, Kubernetes manifests and deployment notes |

![System architecture](REU_Project/REU_SystemArch.png)

## Getting started

Review the [edge setup](REU_Project/README.md), [testbed configuration](REU_Project/config/testbed.yaml) and [testing guide](REU_Project/UE_TESTING_GUIDE.md) before connecting to a deployment. The addresses in the configuration refer to the research testbed.

To run the [cloud storage service](REU_Cloud/storage-app/index.js) locally with Node.js and npm, run these commands from the repository root.

~~~sh
cd REU_Cloud/storage-app
npm ci
node index.js
~~~

From another terminal in the repository root, upload the sample image.

~~~sh
curl -F "file=@REU_Cloud/plane.jpg" http://localhost:8080/data
~~~

The service saves files in its local uploads directory. Cloud inference uses a separate testbed service at POST /predict. The cloud folder contains the storage implementation only.
