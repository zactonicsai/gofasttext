# Common Kubernetes (`kubectl`), Helm (`helm`), and Azure CLI AKS (`az aks`) Issues & Diagnostic Commands

This playbook maps the **24 fastText classification labels** in `data/issue_catalog.tsv` to the exact **`kubectl`**, **`helm`**, and **`az` (Azure CLI / AKS)** commands needed to **identify** the root cause and **capture diagnostic logs**.

---

## Quick Index by Tool Domain

- **Kubernetes Core (`kubectl`)** — 9 classes (`__label__k8s_*`)
- **Helm Releases & Charts (`helm`)** — 6 classes (`__label__helm_*`)
- **Azure Kubernetes Service (`az aks`)** — 9 classes (`__label__aks_*`)

---

## 1. Kubernetes Core Issues (`kubectl`)

### 1.1 `__label__k8s_crashloop_backoff` — Pod `CrashLoopBackOff` / Application Startup Crash
- **Common Symptoms:** `Back-off restarting failed container`, `Reason: CrashLoopBackOff`, `Exit Code: 1` / `127` / `139`.
- **Identify Command:**
  ```bash
  kubectl get pods -n <ns> -o wide && kubectl describe pod <pod> -n <ns>
  ```
- **Log Command:**
  ```bash
  kubectl logs <pod> -n <ns> --previous --tail=200 && \
    kubectl get events -n <ns> --field-selector involvedObject.name=<pod> --sort-by=.lastTimestamp
  ```

### 1.2 `__label__k8s_oom_killed` — Container `OOMKilled` (Exit Code `137`)
- **Common Symptoms:** `Last State: Terminated, Reason: OOMKilled, Exit Code: 137`, memory cgroup limit exceeded.
- **Identify Command:**
  ```bash
  kubectl get pod <pod> -n <ns> -o jsonpath='{.status.containerStatuses[*].lastState.terminated}' && \
    kubectl top pod <pod> -n <ns> --containers
  ```
- **Log Command:**
  ```bash
  kubectl describe pod <pod> -n <ns> | grep -A12 -E 'Last State|Limits|Events' && \
    kubectl logs <pod> -n <ns> --previous --tail=100
  ```

### 1.3 `__label__k8s_image_pull_error` — `ImagePullBackOff` / `ErrImagePull`
- **Common Symptoms:** `Failed to pull image`, `manifest unknown`, `pull access denied`, `InvalidImageName`, `toomanyrequests`.
- **Identify Command:**
  ```bash
  kubectl describe pod <pod> -n <ns> | grep -A10 'Events:' && \
    kubectl get pod <pod> -n <ns> -o jsonpath='{.spec.imagePullSecrets}{"\n"}{.spec.containers[*].image}'
  ```
- **Log Command:**
  ```bash
  kubectl get events -n <ns> --field-selector reason=Failed --sort-by=.lastTimestamp > image-pull-events.log && \
    cat image-pull-events.log
  ```

### 1.4 `__label__k8s_pending_scheduling` — Pod `Pending` / `FailedScheduling`
- **Common Symptoms:** `0/N nodes are available: Insufficient cpu`, `Insufficient memory`, `had untolerated taint`, `didn't match Pod's node affinity/selector`.
- **Identify Command:**
  ```bash
  kubectl describe pod <pod> -n <ns> && kubectl describe nodes | grep -A6 'Allocated resources'
  ```
- **Log Command:**
  ```bash
  kubectl get events -n <ns> --field-selector reason=FailedScheduling --sort-by=.lastTimestamp > scheduling-events.log && \
    cat scheduling-events.log
  ```

### 1.5 `__label__k8s_config_secret_missing` — `CreateContainerConfigError` (Missing ConfigMap/Secret)
- **Common Symptoms:** `Error: configmap "<name>" not found`, `secret "<name>" not found`, `couldn't find key <key> in Secret`.
- **Identify Command:**
  ```bash
  kubectl describe pod <pod> -n <ns> && kubectl get configmap,secret -n <ns>
  ```
- **Log Command:**
  ```bash
  kubectl get events -n <ns> --field-selector involvedObject.name=<pod> --sort-by=.lastTimestamp > config-error-events.log && \
    cat config-error-events.log
  ```

### 1.6 `__label__k8s_probe_failed` — Readiness / Liveness / Startup Probe Failed
- **Common Symptoms:** `Warning Unhealthy: Readiness probe failed: HTTP probe failed with statuscode: 503`, `Liveness probe failed: connection refused`.
- **Identify Command:**
  ```bash
  kubectl describe pod <pod> -n <ns> | grep -E 'Liveness|Readiness|Startup|Unhealthy' -A5 && \
    kubectl get endpoints <svc> -n <ns>
  ```
- **Log Command:**
  ```bash
  kubectl get events -n <ns> --field-selector reason=Unhealthy --sort-by=.lastTimestamp && \
    kubectl logs <pod> -n <ns> --tail=150
  ```

### 1.7 `__label__k8s_pvc_volume_mount` — PVC `Pending` / `FailedMount` / `FailedAttachVolume`
- **Common Symptoms:** `Unable to attach or mount volumes: timed out waiting for the condition`, `persistentvolumeclaim is not bound`, `Multi-Attach error`.
- **Identify Command:**
  ```bash
  kubectl get pvc,pv,storageclass -n <ns> && kubectl describe pvc <pvc> -n <ns> && kubectl get volumeattachment
  ```
- **Log Command:**
  ```bash
  kubectl get events -n <ns> --field-selector reason=FailedMount --sort-by=.lastTimestamp && \
    kubectl describe pod <pod> -n <ns>
  ```

### 1.8 `__label__k8s_dns_service_network` — Service Unreachable / CoreDNS / NetworkPolicy
- **Common Symptoms:** `dial tcp: lookup <svc>.<ns>.svc.cluster.local: no such host`, `connect: connection refused`, empty Service Endpoints, NetworkPolicy drop.
- **Identify Command:**
  ```bash
  kubectl get svc,endpoints,networkpolicy -n <ns> && \
    kubectl get pods -n kube-system -l k8s-app=kube-dns -o wide
  ```
- **Log Command:**
  ```bash
  kubectl logs -n kube-system -l k8s-app=kube-dns --tail=150 && \
    kubectl get events -n kube-system --sort-by=.lastTimestamp
  ```

### 1.9 `__label__k8s_rbac_forbidden` — RBAC `Forbidden` (`403` Permission Denied)
- **Common Symptoms:** `Error from server (Forbidden): <resource> is forbidden: User "system:serviceaccount:<ns>:<sa>" cannot list resource`.
- **Identify Command:**
  ```bash
  kubectl auth can-i <verb> <resource> --as=system:serviceaccount:<ns>:<sa> -n <ns> && \
    kubectl get rolebinding,clusterrolebinding -A | grep <sa>
  ```
- **Log Command:**
  ```bash
  kubectl logs <pod> -n <ns> --tail=100 | grep -i forbidden && \
    kubectl auth can-i --list --as=system:serviceaccount:<ns>:<sa> -n <ns>
  ```

---

## 2. Helm Release & Chart Issues (`helm`)

### 2.1 `__label__helm_operation_in_progress` — Release Stuck (`another operation is in progress`)
- **Common Symptoms:** `Error: UPGRADE FAILED: another operation (install/upgrade/rollback) is in progress`, status `pending-upgrade` / `pending-install`.
- **Identify Command:**
  ```bash
  helm list -a -n <ns> && helm history <release> -n <ns>
  ```
- **Log Command:**
  ```bash
  helm status <release> -n <ns> --show-desc && \
    kubectl get secrets -n <ns> -l owner=helm,name=<release> -o wide
  ```

### 2.2 `__label__helm_resource_already_exists` — Conflict (`resource already exists` / invalid ownership metadata)
- **Common Symptoms:** `rendered manifests contain a resource that already exists`, `invalid ownership metadata; label validation error: missing key "app.kubernetes.io/managed-by"`.
- **Identify Command:**
  ```bash
  kubectl get <kind> <name> -n <ns> -o yaml | grep -E 'managed-by|meta.helm.sh' -A2 && helm list -A
  ```
- **Log Command:**
  ```bash
  helm upgrade --install <release> <chart> -n <ns> --dry-run=server --debug 2>&1 | tee helm-conflict.log
  ```

### 2.3 `__label__helm_template_values_error` — Template Rendering / `values.yaml` / Schema Error
- **Common Symptoms:** `template: ... nil pointer evaluating interface {}`, `error converting YAML to JSON`, `values don't meet the specifications of the schema(s)`.
- **Identify Command:**
  ```bash
  helm lint <chart> -f values.yaml && helm get values <release> -n <ns> -a
  ```
- **Log Command:**
  ```bash
  helm template <release> <chart> -n <ns> -f values.yaml --debug 2>&1 | tee helm-template-debug.log
  ```

### 2.4 `__label__helm_repo_chart_not_found` — Chart / Version Not Found or OCI Registry Error
- **Common Symptoms:** `Error: failed to download`, `chart "<name>" version "<ver>" not found in repository`, `oci://... 401 Unauthorized`.
- **Identify Command:**
  ```bash
  helm repo list && helm repo update && helm search repo <chart> --versions
  ```
- **Log Command:**
  ```bash
  helm pull <chart> --version <ver> --debug 2>&1 | tee helm-pull.log
  ```

### 2.5 `__label__helm_hook_atomic_timeout` — Hook Job Failed or `--wait` / `--atomic` Timeout
- **Common Symptoms:** `pre-upgrade hooks failed: job failed: BackoffLimitExceeded`, `Release failed, and has been rolled back due to atomic being set: timed out waiting for the condition`.
- **Identify Command:**
  ```bash
  helm status <release> -n <ns> && helm get hooks <release> -n <ns> && kubectl get jobs,pods -n <ns>
  ```
- **Log Command:**
  ```bash
  kubectl logs -n <ns> -l app.kubernetes.io/instance=<release> --all-containers=true --tail=150 && \
    kubectl get events -n <ns> --sort-by=.lastTimestamp
  ```

### 2.6 `__label__helm_webhook_api_deprecated` — Admission Webhook Error or Deprecated API Version
- **Common Symptoms:** `Internal error occurred: failed calling webhook`, `no endpoints available for service`, `unable to recognize "": no matches for kind "Ingress" in version "networking.k8s.io/v1beta1"`.
- **Identify Command:**
  ```bash
  kubectl get validatingwebhookconfigurations,mutatingwebhookconfigurations && \
    helm get manifest <release> -n <ns> | grep '^apiVersion:'
  ```
- **Log Command:**
  ```bash
  helm upgrade --install <release> <chart> -n <ns> --dry-run=server --debug 2>&1 | tee helm-webhook.log && \
    kubectl get events -A --sort-by=.lastTimestamp | tail -n 40
  ```

---

## 3. Azure CLI & AKS Issues (`az aks`)

### 3.1 `__label__aks_acr_pull_unauthorized` — AKS Cannot Pull from ACR (`*.azurecr.io` 401 Unauthorized)
- **Common Symptoms:** `Failed to pull image "<name>.azurecr.io/...": 401 Unauthorized`, `authentication required`, missing `AcrPull` role on kubelet identity.
- **Identify Command:**
  ```bash
  az aks check-acr --resource-group <rg> --name <aks-cluster> --acr <acr-name>.azurecr.io
  ```
- **Log Command:**
  ```bash
  az acr repository show-tags --name <acr-name> --repository <repo> -o table && \
    kubectl describe pod <pod> -n <ns>
  ```

### 3.2 `__label__aks_auth_kubelogin_kubeconfig` — AKS API Auth / `kubelogin` / Private Cluster Timeout
- **Common Symptoms:** `kubelogin` Entra ID / AAD token error, `You must be logged in to the server (Unauthorized)`, `Unable to connect to the server: dial tcp ...:443: i/o timeout` on private AKS or authorized-IP restricted cluster.
- **Identify Command:**
  ```bash
  az aks show -g <rg> -n <aks-cluster> --query '{fqdn:fqdn,privateCluster:apiServerAccessProfile.enablePrivateCluster,authIPs:apiServerAccessProfile.authorizedIpRanges}' -o json && \
    az aks get-credentials -g <rg> -n <aks-cluster> --overwrite-existing
  ```
- **Log Command:**
  ```bash
  az aks command invoke -g <rg> -n <aks-cluster> --command "kubectl get nodes -o wide" && \
    kubelogin convert-kubeconfig -l azurecli
  ```

### 3.3 `__label__aks_nodepool_scale_quota` — AKS Node Pool Scale / Autoscaler Failure (`QuotaExceeded`, `SkuNotAvailable`)
- **Common Symptoms:** `QuotaExceeded: Operation could not be completed as it results in exceeding approved standardDSv3Family Cores quota`, `SkuNotAvailable`, cluster-autoscaler `failed to increase node group size`.
- **Identify Command:**
  ```bash
  az aks nodepool show -g <rg> --cluster-name <aks-cluster> -n <nodepool> --query '{state:provisioningState,code:powerState.code,count:count,vmSize:vmSize}' && \
    az vm list-usage --location <region> -o table
  ```
- **Log Command:**
  ```bash
  az monitor activity-log list -g <rg> --offset 6h --status Failed -o table && \
    kubectl logs -n kube-system -l app=cluster-autoscaler --tail=120
  ```

### 3.4 `__label__aks_cni_subnet_ip_exhaustion` — Azure CNI Subnet IP Exhaustion (`SubnetIsFull`)
- **Common Symptoms:** `SubnetIsFull`, `FailedCreatePodSandBox`, `azure-vnet: Failed to allocate address: No available addresses` on Azure CNI subnet.
- **Identify Command:**
  ```bash
  az aks show -g <rg> -n <aks-cluster> --query networkProfile -o json && \
    az network vnet subnet show --ids <subnet-id> --query '{prefix:addressPrefix,usedIPs:length(ipConfigurations)}' -o json
  ```
- **Log Command:**
  ```bash
  kubectl get events -A --field-selector reason=FailedCreatePodSandBox --sort-by=.lastTimestamp && \
    az monitor activity-log list -g <rg> --offset 6h -o table
  ```

### 3.5 `__label__aks_node_notready_pleg` — AKS Node `NotReady` / Kubelet Stopped / PLEG / `DiskPressure`
- **Common Symptoms:** `Node <aks-nodepool1-...> status is now: NodeNotReady`, `PLEG is not healthy: pleg was last seen active 4m ago`, `Kubelet stopped posting node status`, `DiskPressure`.
- **Identify Command:**
  ```bash
  kubectl get nodes -o wide && kubectl describe node <node> | grep -A12 'Conditions:' && \
    az aks nodepool list -g <rg> --cluster-name <aks-cluster> -o table
  ```
- **Log Command:**
  ```bash
  az vmss list-instances -g MC_<rg>_<aks-cluster>_<region> -n <vmss-name> -o table && \
    kubectl get events --field-selector involvedObject.kind=Node --sort-by=.lastTimestamp
  ```

### 3.6 `__label__aks_csi_disk_file_storage` — AKS Azure Disk / Azure File CSI Attach or Mount Error
- **Common Symptoms:** `csi.azuredisk.storage.azure.com: AttachVolume.Attach failed`, `disk and node are in different availability zones`, `MaxDataDiskCountExceeded`, Azure File `mount error(13): Permission denied` / storage firewall block.
- **Identify Command:**
  ```bash
  kubectl describe pvc <pvc> -n <ns> && \
    az disk list -g MC_<rg>_<aks-cluster>_<region> --query "[].{name:name,zones:zones,state:diskState}" -o table
  ```
- **Log Command:**
  ```bash
  kubectl logs -n kube-system -l app=csi-azuredisk-controller -c azuredisk --tail=150 && \
    kubectl logs -n kube-system -l app=csi-azurefile-controller -c azurefile --tail=150
  ```

### 3.7 `__label__aks_workload_identity_keyvault` — AKS Workload Identity / Key Vault CSI (`AADSTS70021`)
- **Common Symptoms:** `AADSTS70021: No matching federated identity record found for presented assertion`, `failed to mount secrets store objects`, Key Vault `403 ForbiddenByRbac` from pod.
- **Identify Command:**
  ```bash
  az aks show -g <rg> -n <aks-cluster> --query '{oidcIssuer:oidcIssuerProfile.issuerUrl,workloadIdentity:securityProfile.workloadIdentity.enabled}' -o json && \
    az identity federated-credential list --identity-name <uami> -g <rg> -o table
  ```
- **Log Command:**
  ```bash
  kubectl logs -n kube-system -l app=secrets-store-csi-driver --tail=100 && \
    kubectl logs -n kube-system -l app=csi-secrets-store-provider-azure --tail=100
  ```

### 3.8 `__label__aks_lb_ingress_snat_network` — AKS LoadBalancer `<pending>` / `EnsuringLoadBalancerFailed` / SNAT Exhaustion
- **Common Symptoms:** `ServiceEXTERNAL-IP <pending>`, `Warning EnsuringLoadBalancerFailed: authorization failed for subnet`, intermittent outbound timeouts due to Azure LB SNAT port exhaustion.
- **Identify Command:**
  ```bash
  kubectl describe svc <lb-svc> -n <ns> && \
    az network lb list -g MC_<rg>_<aks-cluster>_<region> -o table
  ```
- **Log Command:**
  ```bash
  kubectl get events -n <ns> --field-selector reason=EnsuringLoadBalancerFailed --sort-by=.lastTimestamp && \
    az aks egress-endpoints list -g <rg> -n <aks-cluster> -o table
  ```

### 3.9 `__label__aks_upgrade_pdb_drain_failed` — AKS Upgrade Blocked (`PodDrainFailure` / `PodDisruptionBudget`)
- **Common Symptoms:** `az aks upgrade` fails with `PodDrainFailure` / `Cannot evict pod as it would violate the pod's disruption budget`, cluster `provisioningState: Failed` during node surge.
- **Identify Command:**
  ```bash
  az aks show -g <rg> -n <aks-cluster> --query '{provisioningState:provisioningState,version:kubernetesVersion}' -o json && \
    kubectl get pdb -A
  ```
- **Log Command:**
  ```bash
  az aks get-upgrades -g <rg> -n <aks-cluster> -o table && \
    az monitor activity-log list -g <rg> --offset 12h --query "[?status.value=='Failed']" -o json
  ```
