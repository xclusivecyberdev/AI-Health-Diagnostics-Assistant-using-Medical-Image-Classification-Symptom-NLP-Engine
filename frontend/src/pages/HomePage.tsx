import React from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Grid,
  Card,
  CardContent,
  CardActions,
  Typography,
  Button,
  Box,
  Alert,
} from '@mui/material'
import {
  Image as ImageIcon,
  Description as DescriptionIcon,
  MergeType as MergeIcon,
} from '@mui/icons-material'

const HomePage: React.FC = () => {
  const navigate = useNavigate()

  const features = [
    {
      title: 'Medical Image Analysis',
      description: 'Upload medical images (X-rays, retinal scans, skin lesions) for AI-powered analysis with explainable heatmaps.',
      icon: <ImageIcon sx={{ fontSize: 60, color: 'primary.main' }} />,
      path: '/image-analysis',
      capabilities: [
        'Pneumonia detection from chest X-rays',
        'Diabetic retinopathy screening',
        'Skin lesion classification',
        'Grad-CAM visualization'
      ]
    },
    {
      title: 'Symptom Analysis',
      description: 'Describe your symptoms in natural language and receive AI-powered condition suggestions.',
      icon: <DescriptionIcon sx={{ fontSize: 60, color: 'secondary.main' }} />,
      path: '/symptom-analysis',
      capabilities: [
        'Natural language understanding',
        'Medical term extraction (NER)',
        'Knowledge graph matching',
        'Risk categorization'
      ]
    },
    {
      title: 'Multi-Modal Analysis',
      description: 'Combine both image and symptom analysis for comprehensive assessment.',
      icon: <MergeIcon sx={{ fontSize: 60, color: 'success.main' }} />,
      path: '/combined-analysis',
      capabilities: [
        'Integrated diagnosis',
        'Cross-modal correlation',
        'Enhanced confidence scoring',
        'Comprehensive recommendations'
      ]
    }
  ]

  return (
    <Box>
      <Typography variant="h3" component="h1" gutterBottom align="center" sx={{ mb: 2 }}>
        Welcome to AI Health Diagnostics Assistant
      </Typography>

      <Alert severity="info" sx={{ mb: 4 }}>
        This application uses advanced AI to analyze medical images and symptoms.
        It provides preliminary risk indicators only and should never replace professional medical diagnosis.
      </Alert>

      <Grid container spacing={4}>
        {features.map((feature, index) => (
          <Grid item xs={12} md={4} key={index}>
            <Card
              sx={{
                height: '100%',
                display: 'flex',
                flexDirection: 'column',
                transition: 'transform 0.2s',
                '&:hover': {
                  transform: 'translateY(-4px)',
                  boxShadow: 4,
                }
              }}
            >
              <CardContent sx={{ flexGrow: 1 }}>
                <Box sx={{ display: 'flex', justifyContent: 'center', mb: 2 }}>
                  {feature.icon}
                </Box>
                <Typography variant="h5" component="h2" gutterBottom align="center">
                  {feature.title}
                </Typography>
                <Typography variant="body2" color="text.secondary" paragraph>
                  {feature.description}
                </Typography>
                <Typography variant="subtitle2" gutterBottom sx={{ mt: 2 }}>
                  Capabilities:
                </Typography>
                <ul style={{ paddingLeft: 20 }}>
                  {feature.capabilities.map((cap, i) => (
                    <li key={i}>
                      <Typography variant="body2" color="text.secondary">
                        {cap}
                      </Typography>
                    </li>
                  ))}
                </ul>
              </CardContent>
              <CardActions>
                <Button
                  fullWidth
                  variant="contained"
                  onClick={() => navigate(feature.path)}
                >
                  Get Started
                </Button>
              </CardActions>
            </Card>
          </Grid>
        ))}
      </Grid>

      <Box sx={{ mt: 6 }}>
        <Typography variant="h5" gutterBottom>
          How It Works
        </Typography>
        <Grid container spacing={3}>
          <Grid item xs={12} md={3}>
            <Typography variant="h6" color="primary">1. Upload</Typography>
            <Typography variant="body2">
              Upload medical images or describe your symptoms
            </Typography>
          </Grid>
          <Grid item xs={12} md={3}>
            <Typography variant="h6" color="primary">2. Analyze</Typography>
            <Typography variant="body2">
              AI models process your data using deep learning
            </Typography>
          </Grid>
          <Grid item xs={12} md={3}>
            <Typography variant="h6" color="primary">3. Review</Typography>
            <Typography variant="body2">
              Get detailed results with confidence scores and explanations
            </Typography>
          </Grid>
          <Grid item xs={12} md={3}>
            <Typography variant="h6" color="primary">4. Consult</Typography>
            <Typography variant="body2">
              Share results with healthcare professionals
            </Typography>
          </Grid>
        </Grid>
      </Box>

      <Alert severity="warning" sx={{ mt: 4 }}>
        <Typography variant="h6" gutterBottom>Important Safety Information</Typography>
        <ul>
          <li>This tool is for informational purposes only</li>
          <li>High-risk results require immediate medical attention</li>
          <li>Always verify findings with qualified healthcare providers</li>
          <li>Do not use this tool for emergency medical situations</li>
        </ul>
      </Alert>
    </Box>
  )
}

export default HomePage
