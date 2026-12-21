# REU Edge inference deployment

This package defines ten individually addressable Edge workers. It does not delete existing pods, Deployments, or images.

## Image

The manifest uses `supritkumar17/reu-edge-inference:1.0.0`.

From this directory, build and push the image using an account authorized for the `supritkumar17` registry namespace:

```bash
docker build -t supritkumar17/reu-edge-inference:1.0.0 .
docker push supritkumar17/reu-edge-inference:1.0.0
```

Registry login is intentionally not automated; authenticate with Docker before pushing. Confirm that all Kubernetes nodes can pull this image before applying the manifest.

The image was imported directly into the single-node MicroK8s containerd store and is currently running there. The Docker Hub push completed successfully with tag `1.0.0` and digest `sha256:778d82f4c1de1ff635ea2f36104c32d7c8e11309236c8046f9be01d60211ea72`. A later independent manifest inspection timed out, so the successful push receipt is the available registry confirmation.

## Apply

The NodePorts preserve the existing mapping and add Edge10:

- Edge1-3: `30081`-`30083`
- Scheduler: `30084` (reserved, not allocated to an Edge service)
- Edge4-9: `30085`-`30090`
- Edge10: `30091`

The manifest has already been applied to the current MicroK8s cluster. All ten Deployments are Ready, all ten health endpoints return HTTP 200, and image classification was verified on all ten NodePorts. To re-apply after making a manifest change:

```bash
microk8s kubectl apply -f edge-deployments.yaml
microk8s kubectl rollout status deployment/edge-node1
```

Repeat the rollout-status command for `edge-node2` through `edge-node10`, then inspect:

```bash
microk8s kubectl get deployments,pods,services -o wide
```

The names in Kubernetes are Deployment names `edge-node1` through `edge-node10`; ReplicaSet-managed Pod names include a generated suffix. Applying this manifest updates those Deployments and adds Edge10. The legacy `amogh0709/fastapi-application:v5` image tag was removed from local Docker and MicroK8s after rollout verification. The scheduler and unrelated image tags were preserved.

## API and telemetry

Each worker exposes `/health`, `/predict` (multipart image upload), `/metrics`, `/status`, and `/model_info` on container port 8000. Cloud forwarding from an Edge worker is disabled by default; the configured storage upload endpoint is `http://172.16.23.128:8080/data` and can be enabled with `FORWARD_TO_CLOUD=true` after validating that path. The gateway is `172.16.23.2`; it is network routing information, not an HTTP endpoint. CoreEdge has verified Cloud5 inference separately on port 8000.

The CoreEdge scheduler uses Cloud5 inference at `http://172.16.23.128:8000/predict`; the separate storage upload service is `http://172.16.23.128:8080/data`. The scheduler remains exposed at NodePort `30084` and is deployed as `supritkumar17/reu-decision-scheduler:1.1.0`, with trained GRU, GAT, and MaskablePPO checkpoints bundled in the CoreEdge image.
