output "vpc_id" {
  value       = aws_vpc.strataroute.id
  description = "ID of the StrataRoute VPC"
}

output "artifact_bucket_name" {
  value       = aws_s3_bucket.artifacts.bucket
  description = "S3 bucket storing versioned ML router models and evaluation traces"
}

output "ecr_repository_url" {
  value       = aws_ecr_repository.gateway.repository_url
  description = "ECR URL for pushing StrataRoute gateway container images"
}

output "gateway_iam_role_arn" {
  value       = aws_iam_role.gateway_task.arn
  description = "Least-privilege IAM role ARN for gateway runtime"
}
