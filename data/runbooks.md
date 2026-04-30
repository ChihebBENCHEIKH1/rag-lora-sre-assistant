# SRE Runbooks

## Runbook: High Memory Usage Alert
**Alert**: memory_usage_percent > 85% for 10 minutes
**Severity**: Warning (>85%), Critical (>95%)

### Steps:
1. SSH into the affected node: `kubectl get nodes` then `kubectl debug node/<name>`
2. Check top memory consumers: `ps aux --sort=-%mem | head -20`
3. Check for memory leaks: compare RSS over time in Grafana
4. If a specific pod: `kubectl top pods -n <namespace> --sort-by=memory`
5. Temporary fix: restart the offending pod
6. Long-term: analyze heap dumps, fix leak, adjust resource limits

## Runbook: Database Connection Pool Exhaustion
**Alert**: db_active_connections > 90% of max_connections
**Severity**: Critical

### Steps:
1. Check current connections: `SELECT count(*) FROM pg_stat_activity;`
2. Find idle connections: `SELECT * FROM pg_stat_activity WHERE state = 'idle' AND query_start < now() - interval '5 minutes';`
3. Kill idle connections: `SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = 'idle in transaction' AND query_start < now() - interval '10 minutes';`
4. Check application connection pool settings (HikariCP, pgBouncer)
5. Increase max_connections if needed (requires restart)
6. Consider adding PgBouncer for connection pooling

## Runbook: Certificate Expiry
**Alert**: ssl_cert_expiry_days < 30
**Severity**: Warning (<30 days), Critical (<7 days)

### Steps:
1. Check cert details: `openssl s_client -connect <host>:443 | openssl x509 -noout -dates`
2. If using cert-manager: `kubectl get certificates -A` and check status
3. If cert-manager failing: check issuer status, DNS challenge configuration
4. Manual renewal: generate CSR, submit to CA, install new cert
5. For Let's Encrypt: check rate limits, DNS propagation
6. Update monitoring to track new expiry date

## Runbook: Disk Space Alert
**Alert**: disk_usage_percent > 80%
**Severity**: Warning (>80%), Critical (>90%)

### Steps:
1. Find large files: `du -sh /* | sort -rh | head -20`
2. Check log rotation: ensure logrotate is configured and running
3. Clean old logs: `journalctl --vacuum-time=7d`
4. Clean Docker: `docker system prune -a --volumes`
5. Clean package cache: `apt clean` or `yum clean all`
6. Check for core dumps: `find / -name 'core.*' -type f`
7. If persistent: add disk space or move data to object storage

## Runbook: Pod Eviction Due to Node Pressure
**Alert**: kube_pod_status_reason{reason="Evicted"} > 0
**Severity**: Warning

### Steps:
1. Check eviction reason: `kubectl describe pod <evicted-pod>`
2. Check node conditions: `kubectl describe node <node> | grep Conditions -A 10`
3. Common causes: DiskPressure, MemoryPressure, PIDPressure
4. For DiskPressure: clean images `crictl rmi --prune`, check ephemeral storage limits
5. For MemoryPressure: identify memory-hungry pods, adjust resource requests
6. Set proper resource requests/limits to prevent noisy neighbor issues
7. Consider pod priority classes for critical workloads
