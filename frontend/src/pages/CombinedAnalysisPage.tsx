import React, { useState } from 'react'
import {
  Box,
  Paper,
  Typography,
  TextField,
  Select,
  MenuItem,
  FormControl,
  InputLabel,
  Button,
  Alert,
  CircularProgress,
  Grid,
  Chip,
  Card,
  CardContent,
} from '@mui/material'
import { useDropzone } from 'react-dropzone'
import { CloudUpload } from '@mui/icons-material'
import axios from 'axios'

interface AnalysisResult {
  analysis_id: string
  combined_assessment: {
    primary_diagnosis: string
    confidence: number
    risk_level: string
    correlation_score: number
    supporting_evidence: string[]
  }
  recommendations: string[]
  explanations: {
    image_explanation: string
    symptom_explanation: string
    fusion_rationale: string
  }
  heatmap_url?: string
}

const CombinedAnalysisPage: React.FC = () => {
  const [imageFile, setImageFile] = useState<File | null>(null)
  const [imagePreview, setImagePreview] = useState<string | null>(null)
  const [imageType, setImageType] = useState<string>('chest_xray')
  const [symptoms, setSymptoms] = useState<string>('')
  const [duration, setDuration] = useState<string>('')
  const [severity, setSeverity] = useState<string>('moderate')
  const [loading, setLoading] = useState<boolean>(false)
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [error, setError] = useState<string | null>(null)

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    accept: {
      'image/*': ['.jpeg', '.jpg', '.png']
    },
    maxFiles: 1,
    onDrop: (acceptedFiles) => {
      if (acceptedFiles.length > 0) {
        const file = acceptedFiles[0]
        setImageFile(file)
        setImagePreview(URL.createObjectURL(file))
      }
    }
  })

  const handleSubmit = async () => {
    if (!imageFile || !symptoms.trim()) {
      setError('Please upload an image and describe your symptoms')
      return
    }

    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const formData = new FormData()
      formData.append('image', imageFile)
      formData.append('image_type', imageType)
      formData.append('symptoms', symptoms)
      if (duration) formData.append('duration', duration)
      if (severity) formData.append('severity', severity)

      const response = await axios.post('/api/v1/analyze/combined', formData, {
        headers: {
          'Content-Type': 'multipart/form-data'
        }
      })

      setResult(response.data)
    } catch (err: any) {
      setError(err.response?.data?.error || 'Analysis failed. Please try again.')
    } finally {
      setLoading(false)
    }
  }

  const getRiskColor = (risk: string) => {
    switch (risk.toLowerCase()) {
      case 'high': return 'error'
      case 'medium': return 'warning'
      case 'low': return 'success'
      default: return 'default'
    }
  }

  return (
    <Box>
      <Typography variant="h4" gutterBottom>
        Multi-Modal Combined Analysis
      </Typography>
      <Typography variant="body1" color="text.secondary" paragraph>
        Upload a medical image and describe your symptoms for comprehensive AI-powered analysis
      </Typography>

      <Grid container spacing={3}>
        {/* Input Section */}
        <Grid item xs={12} md={6}>
          <Paper sx={{ p: 3 }}>
            <Typography variant="h6" gutterBottom>
              1. Upload Medical Image
            </Typography>

            <Box
              {...getRootProps()}
              sx={{
                border: '2px dashed',
                borderColor: isDragActive ? 'primary.main' : 'grey.300',
                borderRadius: 2,
                p: 3,
                textAlign: 'center',
                cursor: 'pointer',
                bgcolor: isDragActive ? 'action.hover' : 'background.paper',
                mb: 2
              }}
            >
              <input {...getInputProps()} />
              <CloudUpload sx={{ fontSize: 48, color: 'primary.main', mb: 1 }} />
              <Typography>
                {isDragActive
                  ? 'Drop the image here'
                  : 'Drag & drop an image, or click to select'}
              </Typography>
              <Typography variant="caption" color="text.secondary">
                Supported: JPEG, PNG (max 10MB)
              </Typography>
            </Box>

            {imagePreview && (
              <Box sx={{ mb: 2 }}>
                <img
                  src={imagePreview}
                  alt="Preview"
                  style={{ width: '100%', maxHeight: 300, objectFit: 'contain' }}
                />
              </Box>
            )}

            <FormControl fullWidth sx={{ mb: 3 }}>
              <InputLabel>Image Type</InputLabel>
              <Select
                value={imageType}
                onChange={(e) => setImageType(e.target.value)}
                label="Image Type"
              >
                <MenuItem value="chest_xray">Chest X-Ray</MenuItem>
                <MenuItem value="retinal_scan">Retinal Scan</MenuItem>
                <MenuItem value="skin_lesion">Skin Lesion</MenuItem>
              </Select>
            </FormControl>

            <Typography variant="h6" gutterBottom sx={{ mt: 3 }}>
              2. Describe Your Symptoms
            </Typography>

            <TextField
              fullWidth
              multiline
              rows={4}
              label="Symptoms"
              placeholder="E.g., I have fever, persistent cough, and shortness of breath for 3 days"
              value={symptoms}
              onChange={(e) => setSymptoms(e.target.value)}
              sx={{ mb: 2 }}
            />

            <Grid container spacing={2}>
              <Grid item xs={12} sm={6}>
                <TextField
                  fullWidth
                  label="Duration"
                  placeholder="E.g., 3 days"
                  value={duration}
                  onChange={(e) => setDuration(e.target.value)}
                />
              </Grid>
              <Grid item xs={12} sm={6}>
                <FormControl fullWidth>
                  <InputLabel>Severity</InputLabel>
                  <Select
                    value={severity}
                    onChange={(e) => setSeverity(e.target.value)}
                    label="Severity"
                  >
                    <MenuItem value="mild">Mild</MenuItem>
                    <MenuItem value="moderate">Moderate</MenuItem>
                    <MenuItem value="severe">Severe</MenuItem>
                  </Select>
                </FormControl>
              </Grid>
            </Grid>

            <Button
              fullWidth
              variant="contained"
              size="large"
              onClick={handleSubmit}
              disabled={loading || !imageFile || !symptoms.trim()}
              sx={{ mt: 3 }}
            >
              {loading ? <CircularProgress size={24} /> : 'Analyze'}
            </Button>
          </Paper>
        </Grid>

        {/* Results Section */}
        <Grid item xs={12} md={6}>
          {error && (
            <Alert severity="error" sx={{ mb: 2 }}>
              {error}
            </Alert>
          )}

          {result && (
            <Paper sx={{ p: 3 }}>
              <Typography variant="h6" gutterBottom>
                Analysis Results
              </Typography>

              <Card sx={{ mb: 2, bgcolor: 'primary.light', color: 'white' }}>
                <CardContent>
                  <Typography variant="h5" gutterBottom>
                    {result.combined_assessment.primary_diagnosis}
                  </Typography>
                  <Box sx={{ display: 'flex', gap: 1, mb: 1 }}>
                    <Chip
                      label={`${(result.combined_assessment.confidence * 100).toFixed(0)}% Confidence`}
                      color="default"
                      sx={{ bgcolor: 'white' }}
                    />
                    <Chip
                      label={result.combined_assessment.risk_level.toUpperCase()}
                      color={getRiskColor(result.combined_assessment.risk_level)}
                    />
                  </Box>
                  <Typography variant="body2">
                    Correlation Score: {(result.combined_assessment.correlation_score * 100).toFixed(0)}%
                  </Typography>
                </CardContent>
              </Card>

              <Typography variant="subtitle1" gutterBottom sx={{ mt: 2 }}>
                Supporting Evidence
              </Typography>
              {result.combined_assessment.supporting_evidence.map((evidence, idx) => (
                <Alert key={idx} severity="info" sx={{ mb: 1 }}>
                  {evidence}
                </Alert>
              ))}

              <Typography variant="subtitle1" gutterBottom sx={{ mt: 3 }}>
                Recommendations
              </Typography>
              {result.recommendations.map((rec, idx) => (
                <Alert
                  key={idx}
                  severity={rec.includes('HIGH RISK') ? 'error' : rec.includes('EMERGENCY') ? 'error' : 'warning'}
                  sx={{ mb: 1 }}
                >
                  {rec}
                </Alert>
              ))}

              {result.heatmap_url && (
                <Box sx={{ mt: 3 }}>
                  <Typography variant="subtitle1" gutterBottom>
                    Grad-CAM Visualization
                  </Typography>
                  <img
                    src={result.heatmap_url}
                    alt="Heatmap"
                    style={{ width: '100%', borderRadius: 8 }}
                  />
                </Box>
              )}

              <Box sx={{ mt: 3 }}>
                <Typography variant="subtitle2" gutterBottom>
                  AI Explanation
                </Typography>
                <Typography variant="body2" paragraph>
                  <strong>Image Analysis:</strong> {result.explanations.image_explanation}
                </Typography>
                <Typography variant="body2" paragraph>
                  <strong>Symptom Analysis:</strong> {result.explanations.symptom_explanation}
                </Typography>
                <Typography variant="body2">
                  <strong>Fusion:</strong> {result.explanations.fusion_rationale}
                </Typography>
              </Box>
            </Paper>
          )}
        </Grid>
      </Grid>
    </Box>
  )
}

export default CombinedAnalysisPage
